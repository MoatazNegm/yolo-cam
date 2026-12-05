import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from imgs import frame, jpeg
from app.main import create_app
from app.store import MAX_FRAMES

FAKE = str(Path(__file__).parent / "fake_worker.py")
FSAM = str(Path(__file__).parent / "fake_sam.py")
P = "/api/train"


@pytest.fixture
def client(cfg):
    cfg.sam_idle_s = 1.0
    app = create_app(cfg, sam_cmd=[sys.executable, FSAM])          # real select/dataset workers (no torch needed)
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


@pytest.fixture
def client_fake(cfg):
    app = create_app(cfg, worker_cmd=lambda j, r: [sys.executable, FAKE, j["type"], j["dir"]], sam_cmd=[sys.executable, FSAM])
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


def wait_job(c, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"{P}/jobs/{jid}").json()
        if j["state"] in ("done", "failed", "cancelled", "interrupted"):
            return j
        time.sleep(0.2)
    raise AssertionError("job timeout")


def mk_session(c, role="train", n=40, name="bottle"):
    oid = c.post(f"{P}/objects", json={"name": name}).json()["id"] if role == "train" else None
    return oid


def upload(c, oid, sid, n, batch=1, w=320, h=240):
    for i in range(0, n, batch):
        files = [("file", (f"f{k}.jpg", jpeg(frame(k, w, h, obj=(30 + (k * 7) % 250, 120))), "image/jpeg")) for k in range(i, min(n, i + batch))]
        r = c.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files=files, data={"t": [str(k * 200) for k in range(i, min(n, i + batch))]})
        assert r.status_code == 201, r.text


def test_object_crud_and_limits(client):
    r = client.post(f"{P}/objects", json={"name": "Bottle"})
    assert r.status_code == 201 and r.json()["sessions"] == []
    oid = r.json()["id"]
    assert client.post(f"{P}/objects", json={"name": "bottle"}).status_code == 409                    # duplicate (case-insensitive)
    for bad in ("", "x" * 41, "a/b", "a\nb", "<script>"):
        assert client.post(f"{P}/objects", json={"name": bad}).status_code == 422, bad
    assert client.patch(f"{P}/objects/{oid}", json={"name": "Water bottle"}).json()["name"] == "Water bottle"
    for i in range(4):
        assert client.post(f"{P}/objects", json={"name": f"o{i}"}).status_code == 201
    assert client.post(f"{P}/objects", json={"name": "sixth"}).status_code == 409
    assert len(client.get(f"{P}/objects").json()["objects"]) == 5
    assert client.delete(f"{P}/objects/{oid}").json() == {"deleted": oid}
    assert client.get(f"{P}/objects/{oid}").status_code == 404


def test_path_traversal_rejected(client):
    oid = client.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = client.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    for bad in ("..", "%2e%2e", "a%2f..%2f..", "..%5c..", "x" * 90):
        assert client.get(f"{P}/objects/{bad}").status_code in (404, 422)
        if bad != "..":        # (a literal ".." is normalised away by the HTTP client itself)
            assert client.get(f"{P}/objects/{oid}/sessions/{bad}").status_code in (404, 422)
            assert client.get(f"{P}/objects/{oid}/sessions/{sid}/frames/{bad}.jpg").status_code in (404, 422)
        assert client.delete(f"{P}/datasets/{bad}").status_code in (404, 422)
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/frames/abc.jpg").status_code == 404
    assert client.post(f"{P}/objects/{oid}/sessions", json={"role": "../x"}).status_code == 422


def test_frame_upload_validation(client):
    oid = client.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = client.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    u = f"{P}/objects/{oid}/sessions/{sid}/frames"
    ok = jpeg(frame(1))
    assert client.post(u, files={"file": ("a.jpg", ok, "image/jpeg")}, data={"t": "5"}).json() == {"fid": "000000", "fids": ["000000"], "count": 1}
    assert client.post(u, files={"file": ("a.jpg", b"GIF89a" + b"0" * 300, "image/jpeg")}).status_code == 422       # magic
    assert client.post(u, files={"file": ("a.jpg", ok[:500], "image/jpeg")}).status_code == 422                    # truncated header
    assert client.post(u, files={"file": ("a.jpg", ok + b"0" * (5 * 1024 * 1024), "image/jpeg")}).status_code == 413  # size
    assert client.post(u, files={"file": ("a.jpg", jpeg(frame(1, 4200, 100)), "image/jpeg")}).status_code == 422   # >4096 px
    assert client.post(u, files={"file": ("a.jpg", jpeg(frame(1, 40, 40)), "image/jpeg")}).status_code == 422       # too small
    r = client.post(u, files=[("file", ("a.jpg", ok, "image/jpeg")), ("file", ("b.jpg", ok, "image/jpeg"))], data={"t": ["1", "2"]})
    assert r.json()["count"] == 3 and r.json()["fids"] == ["000001", "000002"]                                       # batch
    bad_batch = [("file", ("a.jpg", ok, "image/jpeg")), ("file", ("b.jpg", b"nope", "image/jpeg"))]
    assert client.post(u, files=bad_batch).status_code == 422
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}").json()["frames"] == 3                                    # all-or-nothing batch
    assert client.post(f"{u[:-7]}/finish").status_code == 422                                                       # < 30 frames
    assert client.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).status_code == 409                    # one per role


def test_frame_cap(client, monkeypatch):
    import app.store as st
    monkeypatch.setattr(st, "MAX_FRAMES", 4)
    oid = client.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = client.post(f"{P}/objects/{oid}/sessions", json={"role": "val"}).json()["id"]
    upload(client, oid, sid, 4)
    r = client.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files={"file": ("a.jpg", jpeg(frame(1)), "image/jpeg")})
    assert r.status_code == 409 and "at most" in r.json()["error"]


def test_finish_select_job_progress_and_labels_flow(client):
    oid = client.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = client.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(client, oid, sid, 40, batch=8)
    r = client.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={"target_min": 10, "target_max": 20})
    assert r.status_code == 200 and r.json()["state"] == "finished" and r.json()["job"]["type"] == "select"
    assert client.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files={"file": ("a.jpg", jpeg(frame(1)), "image/jpeg")}).status_code == 409
    j = wait_job(client, r.json()["job"]["id"])
    assert j["state"] == "done" and j["error"] is None, j
    # job schema
    pr = j["progress"]
    for k in ("phase", "done", "total", "pct_total", "eta_s", "elapsed_s"):
        assert k in pr
    assert pr["pct_total"] == 100.0 and pr["done"] == pr["total"] > 0
    cnt = j["result"]
    assert cnt["captured"] == 40 and 10 <= cnt["selected"] <= 20
    st = client.get(f"{P}/objects/{oid}/sessions/{sid}").json()
    assert st["selected"] == cnt["selected"] and st["selection"]["captured"] == 40
    fr = client.get(f"{P}/objects/{oid}/sessions/{sid}/frames", params={"set": "selected"}).json()["frames"]
    assert len(fr) == cnt["selected"]
    fid = fr[0]["fid"]
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/frames/{fid}.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/thumbs/{fid}.jpg").status_code == 200
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/preview/{fid}.jpg").status_code == 200
    # seed (fake SAM) -> saved; out-of-frame point rejected; unknown frame rejected
    u = f"{P}/objects/{oid}/sessions/{sid}/seed"
    s = client.post(u, json={"frame_id": fid, "points": [{"x": 100, "y": 100, "label": 1}]})
    assert s.status_code == 200 and len(s.json()["polygon"]) == 4 and s.json()["preview"].startswith("data:image/jpeg")
    assert client.post(u, json={"frame_id": fid, "points": [{"x": 9999, "y": 1, "label": 1}]}).status_code == 422
    assert client.post(u, json={"frame_id": fid, "points": []}).status_code == 422
    assert client.post(u, json={"frame_id": "999999", "points": [{"x": 1, "y": 1}]}).status_code == 404
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/seeds").json()["primary"]["frame_id"] == fid
    assert client.get(f"{P}/status").json()["sam"]["running"] is True
    # SAM worker released when idle
    time.sleep(2.5)
    assert client.get(f"{P}/status").json()["sam"]["running"] is False
    # labels: write two by hand, patch / bulk / polygon edit
    from app.util import write_json_atomic
    sd = client.app.state.store.sdir(oid, sid)
    for f in fr[:3]:
        write_json_atomic(sd / "labels" / f"{f['fid']}.json", {"fid": f["fid"], "polygon": [[10, 10], [60, 10], [60, 80]], "bbox": [10, 10, 60, 80],
                                                                "area": 1750.0, "status": "auto", "flags": ["area_jump"], "seed": False, "w": 320, "h": 240})
    lab = client.get(f"{P}/objects/{oid}/sessions/{sid}/labels", params={"polygons": 1}).json()
    assert lab["summary"]["total"] == 3 and lab["summary"]["flag_counts"] == {"area_jump": 3} and "polygon" in lab["labels"][0]
    f0 = fr[0]["fid"]
    assert client.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"status": "rejected"}).json()["status"] == "rejected"
    assert client.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"status": "bogus"}).status_code == 422
    e = client.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}).json()
    assert e["status"] == "accepted" and e["area"] == 10000.0 and e["edited"]
    assert client.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"polygon": [[0, 0], [1, 1]]}).status_code == 422
    b = client.post(f"{P}/objects/{oid}/sessions/{sid}/labels/bulk", json={"fids": [f["fid"] for f in fr[:3]], "status": "accepted"})
    assert b.json()["updated"] == 3
    assert client.post(f"{P}/objects/{oid}/sessions/{sid}/labels/bulk", json={"fids": ["777777"], "status": "accepted"}).status_code == 404
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}/labels").json()["summary"]["accepted"] == 3
    # storage + delete
    sg = client.get(f"{P}/storage").json()
    assert sg["objects"][0]["bytes"] > 0 and sg["free_disk_mb"] > 0
    assert client.delete(f"{P}/objects/{oid}/sessions/{sid}").status_code == 200
    assert client.get(f"{P}/objects/{oid}/sessions/{sid}").status_code == 404


def test_busy_409_and_cleanup_conflicts(client_fake, cfg):
    c = client_fake
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(c, oid, sid, 30, batch=10)
    sd = c.app.state.store.sdir(oid, sid)
    (sd / "selected").mkdir()
    from app.util import write_json_atomic
    fid = "000000"
    (sd / "selected" / f"{fid}.jpg").write_bytes(jpeg(frame(0)))
    write_json_atomic(sd / "selected" / "index.json", [{"fid": fid, "t_client_ms": 0, "w": 320, "h": 240}])
    import os
    os.environ["FAKE_MODE"] = "hang"
    try:
        r = c.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={})
        job = r.json()["job"]
        assert job["type"] == "select"
        pt = {"frame_id": fid, "points": [{"x": 50, "y": 50, "label": 1}]}
        s = c.post(f"{P}/objects/{oid}/sessions/{sid}/seed", json=pt)
        assert s.status_code == 409 and "busy" in s.json()
        assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"seed_frame_id": fid, "points": pt["points"]}).status_code == 409
        assert c.delete(f"{P}/objects/{oid}").status_code == 409                                  # used by the running job
        assert c.post(f"{P}/datasets/build", json={"object_ids": [oid]}).status_code == 409
        c.post(f"{P}/jobs/{job['id']}/cancel")
    finally:
        os.environ.pop("FAKE_MODE")


def test_propagate_requires_seed_and_starts_job(client_fake):
    c = client_fake
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={}).status_code == 422
    sd = c.app.state.store.sdir(oid, sid)
    (sd / "selected").mkdir()
    from app.util import write_json_atomic
    (sd / "selected" / "000000.jpg").write_bytes(jpeg(frame(0)))
    write_json_atomic(sd / "selected" / "index.json", [{"fid": "000000", "t_client_ms": 0, "w": 320, "h": 240}])
    r = c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"seed_frame_id": "000000", "points": [{"x": 5, "y": 5, "label": 1}], "direction": "forward"})
    assert r.status_code == 201 and r.json()["type"] == "propagate" and r.json()["params"]["seeds"][0]["frame_id"] == "000000"
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"imgsz": 100}).status_code == 422


def test_dataset_build_job_estimate_and_delete(client):
    from test_augment import make_object
    oa, _ = make_object(client.app.state.cfg, "bottle")
    r = client.post(f"{P}/datasets/build", json={"object_ids": [oa], "name": "My set", "imgsz": 320, "seed": 3,
                                                  "augmentation": {"copy_paste_multiplier": 2, "bg_only_fraction": 0.1}})
    assert r.status_code == 201, r.text
    j = wait_job(client, r.json()["id"], 120)
    assert j["state"] == "done", j
    did = j["result"]["dataset_id"]
    assert j["result"]["train_images"] > 20 and j["progress"]["pct_total"] == 100.0
    v = client.get(f"{P}/datasets/{did}/validate").json()
    assert v["ok"] and v["counts"]["train_images"] == j["result"]["train_images"]
    ds = [d for d in client.get(f"{P}/datasets").json()["datasets"] if d["id"] == did][0]
    assert ds["train_images"] == j["result"]["train_images"] and ds["classes"] == ["bottle"]
    e = client.get(f"{P}/estimate", params={"images": ds["train_images"], "epochs": 10, "imgsz": 480, "val_images": ds["val_images"]}).json()
    assert e["minutes_total"] > 0
    assert client.get(f"{P}/datasets/{did}/contact.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"{P}/datasets/{did}").json()["settings"]["seed"] == 3
    assert client.delete(f"{P}/datasets/{did}").json() == {"deleted": did}
    assert client.get(f"{P}/datasets/{did}/validate").status_code == 404
    bad = client.post(f"{P}/datasets/build", json={"object_ids": ["nope"]})
    assert bad.status_code == 404
    assert client.post(f"{P}/datasets/build", json={"object_ids": [oa], "augmentation": {}, "val_policy": "random"}).status_code == 422


def test_api_still_light():
    import app.main  # noqa
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules


def test_sam_worker_released_when_job_starts(client_fake):
    c = client_fake
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(c, oid, sid, 30, batch=10)
    sd = c.app.state.store.sdir(oid, sid)
    (sd / "selected").mkdir()
    from app.util import write_json_atomic
    (sd / "selected" / "000000.jpg").write_bytes(jpeg(frame(0)))
    write_json_atomic(sd / "selected" / "index.json", [{"fid": "000000", "t_client_ms": 0, "w": 320, "h": 240}])
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/seed", json={"frame_id": "000000", "points": [{"x": 50, "y": 50}]}).status_code == 200
    assert c.get(f"{P}/status").json()["sam"]["running"] is True
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={}).json()["job"]["type"] == "select"
    assert c.get(f"{P}/status").json()["sam"]["running"] is False
