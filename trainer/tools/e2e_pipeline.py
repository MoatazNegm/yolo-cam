"""End-to-end test of the data pipeline through the REST API (run inside a container with the trainer image).
  python tools/e2e_pipeline.py --base http://trainer:8800/api/train --out /work/e2e_out \
         --obj bottle:/work/bottle.mp4:39 --obj car:/work/car.mp4:2 [--epochs 4] [--keep]
Per object: create, train+val sessions (different time ranges of the clip, ~5 fps), upload, finish->select, seed (point from the
COCO seg model on the first selected frame), propagate, review summary; then build dataset, estimate, short training, ONNX check."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

import cv2
import numpy as np

T0 = time.time()
TIM = {}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


class Api:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, method, path, body=None, files=None, form=None, raw=False, ok=(200, 201)):
        url = self.base + path
        data, headers = None, {}
        if files is not None:
            bd = uuid.uuid4().hex
            parts = []
            for k, v in (form or []):
                parts.append(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
            for i, b in enumerate(files):
                parts.append(f'--{bd}\r\nContent-Disposition: form-data; name="file"; filename="f{i}.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode() + b + b"\r\n")
            data = b"".join(parts) + f"--{bd}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={bd}"
        elif body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = r.read()
                code = r.status
        except urllib.error.HTTPError as e:
            out, code = e.read(), e.code
        if code not in ok:
            raise SystemExit(f"{method} {path} -> {code}: {out[:300]!r}")
        return out if raw else json.loads(out or b"{}")

    def wait(self, jid, label, every=4.0):
        t = time.time()
        last = None
        while True:
            j = self.call("GET", f"/jobs/{jid}")
            p = j["progress"]
            key = (j["state"], p.get("done"), p.get("epoch"))
            if key != last and time.time() - (last_t if last else 0) > every if last else True:
                log(f"  {label}: {j['state']} {j['phase'][:60]} {p.get('pct_total')}% eta={p.get('eta_s')}s")
                last, last_t = key, time.time()
            if j["state"] in ("done", "failed", "cancelled", "interrupted"):
                TIM[label] = round(time.time() - t, 1)
                if j["state"] != "done":
                    raise SystemExit(f"{label} {j['state']}: {j.get('error')} {j.get('log_tail', [])[-5:]}")
                return j
            time.sleep(1.5)


def clip_frames(path, t_lo, t_hi, fps_target=5.0, max_w=960):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / fps_target))
    out = []
    for i in range(int(n * t_lo), int(n * t_hi)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i) if i == int(n * t_lo) else None
        ok, f = cap.read()
        if not ok:
            break
        if (i - int(n * t_lo)) % step:
            continue
        if f.shape[1] > max_w:
            f = cv2.resize(f, (max_w, round(f.shape[0] * max_w / f.shape[1])), interpolation=cv2.INTER_AREA)
        ok, b = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append((b.tobytes(), int(i / fps * 1000)))
    return out


def upload(api, oid, sid, frames, batch=10):
    for i in range(0, len(frames), batch):
        ch = frames[i:i + batch]
        api.call("POST", f"/objects/{oid}/sessions/{sid}/frames", files=[b for b, _ in ch], form=[("t", t) for _, t in ch])


def seed_point(api, oid, sid, fid, coco_cls):
    from ultralytics import YOLO
    jpg = api.call("GET", f"/objects/{oid}/sessions/{sid}/frames/{fid}.jpg", raw=True)
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    r = YOLO("/weights/yolo26s-seg.pt").predict(img, classes=[coco_cls], conf=0.25, verbose=False, device="cpu")[0]
    if r.boxes is None or not len(r.boxes):
        raise SystemExit(f"seg model found no class {coco_cls} on seed frame {fid}")
    i = int(r.boxes.conf.argmax())
    m = r.masks.data[i].cpu().numpy() > 0.5
    ys, xs = np.nonzero(cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)))
    if not len(xs):
        ys, xs = np.nonzero(m)
    sx, sy = img.shape[1] / m.shape[1], img.shape[0] / m.shape[0]
    return {"x": float(xs.mean() * sx), "y": float(ys.mean() * sy), "label": 1}


def sheet(api, oid, sid, out_png, labels, n=12):
    ls = labels
    flagged = [l for l in ls if l["flags"]][:4]
    rest = [ls[int(i * (len(ls) - 1) / (n - 1))] for i in range(n)]
    pick, seen = [], set()
    for l in flagged + rest:
        if l["fid"] not in seen and len(pick) < n:
            pick.append(l)
            seen.add(l["fid"])
    pick.sort(key=lambda l: l["fid"])
    tiles = []
    for l in pick:
        jpg = api.call("GET", f"/objects/{oid}/sessions/{sid}/preview/{l['fid']}.jpg?w=320", raw=True)
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        cv2.putText(im, f"{l['fid']} {l['status']} {','.join(l['flags'])}"[:44], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2)
        cv2.putText(im, f"{l['fid']} {l['status']} {','.join(l['flags'])}"[:44], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out_png, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://trainer:8800/api/train")
    ap.add_argument("--out", default="/work/e2e_out")
    ap.add_argument("--obj", action="append", required=True, help="name:video:coco_class")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--cp", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    api = Api(a.base)
    rep = {"objects": {}}
    created = []
    try:
        for spec in a.obj:
            name, video, cls = spec.split(":")
            o = api.call("POST", "/objects", {"name": name})
            oid = o["id"]
            created.append(oid)
            r = rep["objects"][name] = {"id": oid}
            for role, (lo, hi) in (("train", (0.0, 0.6)), ("val", (0.65, 1.0))):
                s = api.call("POST", f"/objects/{oid}/sessions", {"role": role})
                fr = clip_frames(video, lo, hi)
                t = time.time()
                upload(api, oid, s["id"], fr)
                r[f"{role}_upload_s"] = round(time.time() - t, 1)
                log(f"{name}/{role}: uploaded {len(fr)} frames in {r[f'{role}_upload_s']}s")
                fin = api.call("POST", f"/objects/{oid}/sessions/{s['id']}/finish", {"target_min": 40, "target_max": 80})
                j = api.wait(fin["job"]["id"], f"select {name}/{role}")
                r[f"{role}_select"] = j["result"]
                r[f"{role}_sid"] = s["id"]
                log(f"  selection {j['result']}")
                if role == "train":
                    sel = api.call("GET", f"/objects/{oid}/sessions/{s['id']}/frames?set=selected")["frames"]
                    pt = seed_point(api, oid, s["id"], sel[len(sel) // 2]["fid"], int(cls))
                    seeds = []
                    for k in range(3):
                        t = time.time()
                        sd = api.call("POST", f"/objects/{oid}/sessions/{s['id']}/seed", {"frame_id": sel[len(sel) // 2]["fid"], "points": [pt]})
                        seeds.append(round(time.time() - t, 2))
                    r["seed_s"] = seeds
                    log(f"  seed (first=cold) wall s: {seeds}, area={sd['area']}, pts={len(sd['polygon'])}")
                    open(os.path.join(a.out, f"seed_{name}.jpg"), "wb").write(__import__("base64").b64decode(sd["preview"].split(",", 1)[1]))
                    p = api.call("POST", f"/objects/{oid}/sessions/{s['id']}/propagate", {"direction": "both"})
                    j = api.wait(p["id"], f"propagate {name}")
                    r["propagate"] = j["result"]
                    log(f"  propagate {j['result']}")
                    ls = api.call("GET", f"/objects/{oid}/sessions/{s['id']}/labels")
                    r["labels_summary"] = ls["summary"]
                    sheet(api, oid, s["id"], os.path.join(a.out, f"overlay_{name}.png"), ls["labels"])
                else:
                    # val session: seed + propagate the same way (different background / time range)
                    sel = api.call("GET", f"/objects/{oid}/sessions/{s['id']}/frames?set=selected")["frames"]
                    pt = seed_point(api, oid, s["id"], sel[len(sel) // 2]["fid"], int(cls))
                    api.call("POST", f"/objects/{oid}/sessions/{s['id']}/seed", {"frame_id": sel[len(sel) // 2]["fid"], "points": [pt]})
                    p = api.call("POST", f"/objects/{oid}/sessions/{s['id']}/propagate", {})
                    j = api.wait(p["id"], f"propagate {name}/val")
                    r["val_propagate"] = j["result"]
                    ls = api.call("GET", f"/objects/{oid}/sessions/{s['id']}/labels")
                    r["val_labels_summary"] = ls["summary"]
                    sheet(api, oid, s["id"], os.path.join(a.out, f"overlay_{name}_val.png"), ls["labels"])
        # ---- build ----
        b = api.call("POST", "/datasets/build", {"object_ids": created, "name": "e2e", "imgsz": a.imgsz, "seed": 7,
                                                 "augmentation": {"copy_paste_per_image": a.cp}})
        j = api.wait(b["id"], "build")
        did = j["result"]["dataset_id"]
        rep["build"] = j["result"]
        log(f"build: {j['result']['train_images']} train / {j['result']['val_images']} val, warnings={j['result']['warnings']}")
        open(os.path.join(a.out, "contact.jpg"), "wb").write(api.call("GET", f"/datasets/{did}/contact.jpg", raw=True))
        v = api.call("GET", f"/datasets/{did}/validate")
        rep["validate"] = {"ok": v["ok"], "counts": v["counts"]}
        e = api.call("GET", f"/estimate?images={j['result']['train_images']}&epochs={a.epochs}&imgsz={a.imgsz}&batch=8&val_images={j['result']['val_images']}")
        rep["estimate"] = {k: e[k] for k in ("measured", "basis", "sec_per_epoch", "minutes_total")}
        log("estimate", rep["estimate"])
        # ---- short training ----
        tj = api.call("POST", "/jobs", {"type": "train", "dataset_id": did, "name": "e2e", "imgsz": a.imgsz, "epochs": a.epochs, "batch": 8, "freeze": 10, "patience": 50, "workers": 2})
        j = api.wait(tj["id"], "train", every=10)
        rep["train"] = {"seconds": TIM["train"], "model_id": j["model_id"], "metrics": j["result"]["metrics"], "peak_cgroup_mb": j["progress"]["peak_cgroup_mb"]}
        mid = j["model_id"]
        log("train done", rep["train"])
        import onnx
        mp = f"/data/models/{mid}/model.onnx"
        m = onnx.load(mp)
        shp = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        meta = {p.key: p.value for p in m.metadata_props}
        rep["onnx"] = {"input": shp, "names": meta.get("names"), "outputs": [o.name for o in m.graph.output]}
        onnx.checker.check_model(m)
        log("onnx", rep["onnx"])
    finally:
        rep["timings_s"] = TIM
        json.dump(rep, open(os.path.join(a.out, "e2e_report.json"), "w"), indent=1)
        if not a.keep:
            for did in [d["id"] for d in api.call("GET", "/datasets")["datasets"] if d.get("name") == "e2e"]:
                api.call("DELETE", f"/datasets/{did}", ok=(200, 404, 409))
            for oid in created:
                api.call("DELETE", f"/objects/{oid}", ok=(200, 404, 409))
            for m in api.call("GET", "/models")["models"]:
                if m.get("name") == "e2e":
                    api.call("DELETE", f"/models/{m['id']}", ok=(200, 404, 409))
    log("E2E OK")


if __name__ == "__main__":
    main()
