"""REST routes of the data pipeline (objects, sessions, frames, selection, SAM seed/propagate, labels, dataset build, storage).
Light: never imports torch/ultralytics (SAM runs in subprocesses)."""
import time
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import geom, resources
from .jobs import ACTIVE, Busy
from .samclient import SamUnavailable
from .store import ID_RE, MAX_FRAME_BYTES, Store, StoreError, check_id, dir_bytes
from .util import read_json, slug


class NameReq(BaseModel):
    name: str


class SessionReq(BaseModel):
    role: Literal["train", "val"]


class SelectReq(BaseModel):
    target: Optional[int] = Field(None, ge=5, le=400)
    target_min: Optional[int] = Field(None, ge=5, le=400)
    target_max: Optional[int] = Field(None, ge=5, le=400)
    min_sharpness: Optional[float] = Field(None, ge=0)
    blur_rel: Optional[float] = Field(None, ge=0, le=1)


class FinishReq(SelectReq):
    auto_select: bool = True


class Pt(BaseModel):
    x: float
    y: float
    label: Literal[0, 1] = 1


class SeedReq(BaseModel):
    frame_id: str
    points: list[Pt] = Field(default_factory=list, max_length=8)
    box: Optional[list[float]] = Field(None, min_length=4, max_length=4)
    extra: bool = False          # True: an additional (re-prompt) seed frame instead of replacing the primary seed


class PropagateReq(BaseModel):
    seed_frame_id: Optional[str] = None
    points: list[Pt] = Field(default_factory=list, max_length=8)
    box: Optional[list[float]] = Field(None, min_length=4, max_length=4)
    direction: Literal["both", "forward", "backward"] = "both"
    imgsz: int = Field(512, ge=256, le=1024)


class PatchLabel(BaseModel):
    status: Optional[Literal["accepted", "rejected"]] = None
    polygon: Optional[list[list[float]]] = None


class BulkReq(BaseModel):
    fids: list[str] = Field(min_length=1, max_length=500)
    status: Literal["accepted", "rejected"]


class BuildReq(BaseModel):
    object_ids: list[str] = Field(min_length=1, max_length=5)
    name: Optional[str] = Field(None, max_length=60)
    imgsz: Optional[int] = Field(None, ge=224, le=1280)
    imgsz_hint: Optional[int] = Field(None, ge=224, le=1280)
    augmentation: Optional[dict] = None
    val_policy: Literal["val_sessions", "time_blocks"] = "val_sessions"
    seed: Optional[int] = None


def register(app, cfg, jm, sam, store: Store):
    def err(code, msg, **extra):
        return JSONResponse({"error": msg, **extra}, status_code=code)

    @app.exception_handler(StoreError)
    async def _store_err(request: Request, e: StoreError):
        return JSONResponse({"error": e.msg, **e.extra}, status_code=e.code)

    P = "/api/train"

    def job_uses(oid=None, sid=None, did=None):
        a = jm.active_id()
        if not a:
            return None
        pr = jm.get(a)["params"]
        if oid and (pr.get("object_id") == oid or oid in pr.get("object_ids", [])) and (not sid or pr.get("session_id") in (None, sid)):
            return a
        if did and pr.get("dataset_id") == did:
            return a
        return None

    def start(jtype, params):
        try:
            return jm.start(jtype, params)
        except Busy as e:
            raise StoreError(409, str(e), active_job=e.job_id)

    # ---------------- objects ----------------
    @app.post(P + "/objects", status_code=201)
    def create_object(req: NameReq):
        return store.create_object(req.name)

    @app.get(P + "/objects")
    def list_objects():
        return {"objects": store.list_objects()}

    @app.get(P + "/objects/{oid}")
    def get_object(oid: str):
        return store.object_detail(oid)

    @app.patch(P + "/objects/{oid}")
    def rename_object(oid: str, req: NameReq):
        return store.rename_object(oid, req.name)

    @app.delete(P + "/objects/{oid}")
    def delete_object(oid: str):
        store.odir(oid)
        j = job_uses(oid=oid)
        if j:
            return err(409, "object is used by a running job", active_job=j)
        store.delete_object(oid)
        return {"deleted": oid}

    # ---------------- sessions / frames ----------------
    @app.post(P + "/objects/{oid}/sessions", status_code=201)
    def create_session(oid: str, req: SessionReq):
        return store.create_session(oid, req.role)

    @app.get(P + "/objects/{oid}/sessions/{sid}")
    def get_session(oid: str, sid: str):
        return store.session_status(oid, sid)

    @app.delete(P + "/objects/{oid}/sessions/{sid}")
    def delete_session(oid: str, sid: str):
        store.sdir(oid, sid)
        j = job_uses(oid=oid, sid=sid)
        if j:
            return err(409, "session is used by a running job", active_job=j)
        store.delete_session(oid, sid)
        return {"deleted": sid}

    @app.post(P + "/objects/{oid}/sessions/{sid}/frames", status_code=201)
    def upload_frames(oid: str, sid: str, file: list[UploadFile] = File(...), t: list[str] = Form(default=[])):
        if len(file) > 50:
            raise StoreError(422, "at most 50 frames per request")
        items = []
        for k, f in enumerate(file):
            data = f.file.read(MAX_FRAME_BYTES + 1)
            try:
                tt = int(float(t[k])) if k < len(t) else None
            except ValueError:
                raise StoreError(422, "t must be a number (client ms)")
            items.append((data, tt))
        fids, count = store.add_frames(oid, sid, items)
        return {"fid": fids[0], "fids": fids, "count": count}

    def _sel_params(req):
        return {k: v for k, v in req.model_dump().items() if k != "auto_select" and v is not None}

    def _start_select(oid, sid, req):
        sd = store.sdir(oid, sid)
        if store.session(oid, sid)["state"] != "finished":
            raise StoreError(409, "finish the session first")
        return start("select", {"object_id": oid, "session_id": sid, "params": _sel_params(req), "name": f"select {sid}"})

    @app.post(P + "/objects/{oid}/sessions/{sid}/finish")
    def finish(oid: str, sid: str, req: Optional[FinishReq] = None):
        req = req or FinishReq()
        j = store.finish(oid, sid)
        out = {"state": "finished", "frames": j["frames"], "job": None}
        if req.auto_select:
            try:
                out["job"] = _start_select(oid, sid, req)
            except StoreError as e:
                out["select_error"] = e.msg
                out["active_job"] = e.extra.get("active_job")
        return out

    @app.post(P + "/objects/{oid}/sessions/{sid}/select", status_code=201)
    def select(oid: str, sid: str, req: Optional[SelectReq] = None):
        return _start_select(oid, sid, req or SelectReq())

    @app.get(P + "/objects/{oid}/sessions/{sid}/selection")
    def selection(oid: str, sid: str):
        s = read_json(store.sdir(oid, sid) / "selection.json")
        if s is None:
            raise StoreError(404, "no selection yet")
        return s

    @app.get(P + "/objects/{oid}/sessions/{sid}/frames")
    def list_frames(oid: str, sid: str, set: str = Query("raw")):
        return {"set": set, "frames": store.frames(oid, sid, set)}

    @app.get(P + "/objects/{oid}/sessions/{sid}/frames/{name}")
    def get_frame(oid: str, sid: str, name: str, set: str = Query("selected")):
        fid = name[:-4] if name.endswith(".jpg") else name
        return FileResponse(store.frame_path(oid, sid, fid, "raw" if set == "raw" else "selected"), media_type="image/jpeg")

    @app.get(P + "/objects/{oid}/sessions/{sid}/thumbs/{name}")
    def get_thumb(oid: str, sid: str, name: str):
        fid = name[:-4] if name.endswith(".jpg") else name
        return FileResponse(store.frame_path(oid, sid, fid, "thumb"), media_type="image/jpeg")

    @app.get(P + "/objects/{oid}/sessions/{sid}/preview/{name}")
    def preview(oid: str, sid: str, name: str, w: int = Query(480, ge=64, le=1280)):
        fid = name[:-4] if name.endswith(".jpg") else name
        path = store.frame_path(oid, sid, fid, "selected")
        img = cv2.imread(str(path))
        lab = None
        try:
            lab = store.label(oid, sid, fid)
        except StoreError:
            pass
        s = min(1.0, w / img.shape[1])
        if s < 1:
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if lab and lab.get("polygon"):
            pts = (np.asarray(lab["polygon"]) * s).round().astype(np.int32)
            col = (0, 0, 255) if lab["status"] == "rejected" else (60, 220, 60) if lab["status"] == "accepted" else (0, 220, 255)
            ov = img.copy()
            cv2.fillPoly(ov, [pts], col)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
            cv2.polylines(img, [pts], True, col, 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    # ---------------- SAM seed / propagate ----------------
    def _check_seed_prompt(oid, sid, frame_id, points, box):
        path = store.frame_path(oid, sid, frame_id, "selected")
        sel = {r["fid"]: r for r in read_json(store.sdir(oid, sid) / "selected" / "index.json", [])}
        if frame_id not in sel:
            raise StoreError(422, "seed frame must be one of the selected frames (run selection first)")
        W, H = sel[frame_id]["w"], sel[frame_id]["h"]
        if not points and not box:
            raise StoreError(422, "give at least one point (or a box)")
        for p in points:
            if not (0 <= p.x <= W and 0 <= p.y <= H):
                raise StoreError(422, f"point outside the frame ({W}x{H})")
        if box and not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H):
            raise StoreError(422, f"box must be x1,y1,x2,y2 inside the frame ({W}x{H})")
        return path

    @app.post(P + "/objects/{oid}/sessions/{sid}/seed")
    def seed(oid: str, sid: str, req: SeedReq):
        store.sdir(oid, sid)
        path = _check_seed_prompt(oid, sid, req.frame_id, req.points, req.box)
        a = jm.active_id()
        if a:
            return err(409, "a job is running; interactive labelling is paused", busy=f"job {a} is running", active_job=a)
        pts = [p.model_dump() for p in req.points]
        cold = not sam.running()
        try:
            r = sam.request({"op": "seed", "image": str(path), "points": pts, "box": req.box})
        except SamUnavailable as e:
            return err(503, str(e))
        if not r.get("ok"):
            return err(500, "SAM error: " + str(r.get("error")))
        if r.get("empty"):
            return err(422, "SAM found no object for these points - add/move a point", ms=r.get("ms"))
        seed_rec = {"frame_id": req.frame_id, "points": pts, "box": req.box, "polygon": r["polygon"], "bbox": r["bbox"],
                    "area": r["area"], "created": time.time()}
        store.save_seed(oid, sid, seed_rec, extra=req.extra)
        return {"frame_id": req.frame_id, "polygon": r["polygon"], "bbox": r["bbox"], "area": r["area"],
                "multi_blob": r.get("multi_blob", False), "preview": r["preview"], "ms": r["ms"], "cold_start": cold,
                "extra": req.extra}

    @app.get(P + "/objects/{oid}/sessions/{sid}/seeds")
    def get_seeds(oid: str, sid: str):
        return store.seeds(oid, sid)

    @app.post(P + "/objects/{oid}/sessions/{sid}/propagate", status_code=201)
    def propagate(oid: str, sid: str, req: Optional[PropagateReq] = None):
        req = req or PropagateReq()
        store.sdir(oid, sid)
        saved = store.seeds(oid, sid)
        if req.seed_frame_id:
            _check_seed_prompt(oid, sid, req.seed_frame_id, req.points, req.box)
            prim = {"frame_id": req.seed_frame_id, "points": [p.model_dump() for p in req.points], "box": req.box}
            old = saved.get("primary")
            if not (old and old["frame_id"] == prim["frame_id"] and old.get("points") == prim["points"] and old.get("box") == prim["box"]):
                store.save_seed(oid, sid, prim)
                saved = store.seeds(oid, sid)
        if not saved.get("primary"):
            raise StoreError(422, "no seed yet: POST .../seed first (or pass seed_frame_id + points)")
        seeds = [saved["primary"]] + [e for e in saved["extra"] if e["frame_id"] != saved["primary"]["frame_id"]]
        seeds = [{k: s.get(k) for k in ("frame_id", "points", "box")} for s in seeds]
        return start("propagate", {"object_id": oid, "session_id": sid, "seeds": seeds, "direction": req.direction,
                                   "imgsz": req.imgsz, "name": f"propagate {sid}"})

    # ---------------- labels ----------------
    @app.get(P + "/objects/{oid}/sessions/{sid}/labels")
    def get_labels(oid: str, sid: str, polygons: int = Query(0)):
        labs = store.labels(oid, sid)
        out = []
        for l in labs:
            row = {"fid": l["fid"], "status": l["status"], "flags": l["flags"], "area": l["area"], "bbox": l["bbox"],
                   "seed": l.get("seed", False), "score": l.get("score"),
                   "thumb": f"{P}/objects/{oid}/sessions/{sid}/thumbs/{l['fid']}.jpg",
                   "preview": f"{P}/objects/{oid}/sessions/{sid}/preview/{l['fid']}.jpg"}
            if polygons:
                row["polygon"] = l["polygon"]
            out.append(row)
        summary = {"total": len(out)}
        for k in ("auto", "accepted", "rejected"):
            summary[k] = sum(1 for l in out if l["status"] == k)
        fc = {}
        for l in out:
            for f in l["flags"]:
                fc[f] = fc.get(f, 0) + 1
        summary["flagged"] = sum(1 for l in out if l["flags"])
        summary["flag_counts"] = fc
        return {"labels": out, "summary": summary}

    @app.patch(P + "/objects/{oid}/sessions/{sid}/labels/{fid}")
    def patch_label(oid: str, sid: str, fid: str, req: PatchLabel):
        l = store.label(oid, sid, fid)
        if req.status is None and req.polygon is None:
            raise StoreError(422, "give status and/or polygon")
        if req.polygon is not None:
            try:
                poly = geom.validate_polygon(req.polygon, l["w"], l["h"])
            except ValueError as e:
                raise StoreError(422, str(e))
            l.update(polygon=poly, bbox=geom.poly_bbox(poly), area=round(geom.poly_area(poly), 1), edited=True, manual=True)
            l["status"] = req.status or "accepted"
            l["flags"] = [f for f in l["flags"] if f not in ("lost", "tiny")]
        if req.status:
            l["status"], l["manual"] = req.status, True
        store.write_label(oid, sid, l)
        return l

    @app.post(P + "/objects/{oid}/sessions/{sid}/labels/bulk")
    def bulk(oid: str, sid: str, req: BulkReq):
        for f in req.fids:
            store.label(oid, sid, f)
        return {"updated": store.set_status(oid, sid, req.fids, req.status)}

    # ---------------- datasets ----------------
    @app.post(P + "/datasets/build", status_code=201)
    def build(req: BuildReq):
        for oid in req.object_ids:
            store.odir(oid)
        disk = resources.free_disk_mb(cfg.data)
        if disk < cfg.min_free_disk_mb:
            return err(409, f"Only {disk:.0f} MB free disk in /data (need >= {cfg.min_free_disk_mb} MB).")
        name = req.name or "-".join(store.odir(o).name.split("-")[0] for o in req.object_ids)
        did = f"d{time.strftime('%Y%m%d-%H%M%S')}-{slug(name)}"
        params = {"object_ids": req.object_ids, "name": name, "dataset_id": did, "imgsz": req.imgsz or req.imgsz_hint or 480,
                  "augmentation": req.augmentation or {}, "val_policy": req.val_policy, "seed": req.seed}
        return start("dataset", params)

    @app.get(P + "/datasets/{did}")
    def dataset_info(did: str):
        check_id(did, "dataset")
        b = read_json(cfg.datasets / did / "build.json")
        if b is None:
            raise StoreError(404, "dataset not found")
        return b

    @app.get(P + "/datasets/{did}/contact.jpg")
    def contact(did: str):
        check_id(did, "dataset")
        p = cfg.datasets / did / "contact.jpg"
        if not p.is_file():
            raise StoreError(404, "no contact sheet")
        return FileResponse(p, media_type="image/jpeg")

    @app.delete(P + "/datasets/{did}")
    def delete_dataset(did: str):
        import shutil
        check_id(did, "dataset")
        d = cfg.datasets / did
        if not d.is_dir():
            raise StoreError(404, "dataset not found")
        j = job_uses(did=did)
        if j:
            return err(409, "dataset is used by a running job", active_job=j)
        shutil.rmtree(d)
        return {"deleted": did}

    # ---------------- housekeeping ----------------
    @app.get(P + "/storage")
    def storage():
        ds = [{"id": d.name, "bytes": dir_bytes(d)} for d in sorted(cfg.datasets.iterdir()) if d.is_dir() and not d.name.startswith(".")] if cfg.datasets.exists() else []
        return {"free_disk_mb": round(resources.free_disk_mb(cfg.data)), "objects": store.usage(), "datasets": ds,
                "models_bytes": dir_bytes(cfg.models), "jobs_bytes": dir_bytes(cfg.jobs)}

    @app.get(P + "/sam")
    def sam_status():
        return sam.status()

    @app.post(P + "/sam/stop")
    def sam_stop():
        sam.stop()
        return sam.status()
