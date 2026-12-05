"""Custom (user-trained) model slot: non-640 input size, hot reload, per-model exclude, fallbacks."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))
import cv2
import numpy as np
import pytest
import detector as D
import server
from custom import CustomSlot
from test_detector import _proto_from_gt, _iou

SZ = 480


def make_onnx(path, size=SZ, names="{0: 'bottle', 1: 'cup'}", cls=0):
    """Tiny ONNX with the trainer's output layout: output0 [1,300,38] (constant: one box) + output1 protos [1,32,size/4,size/4]."""
    import onnx
    from onnx import TensorProto as T, helper as H, numpy_helper as N
    o0 = np.zeros((1, 300, 38), np.float32)
    o0[0, 0, :6] = [size * 0.2, size * 0.2, size * 0.6, size * 0.6, 0.9, cls]
    o0[0, 0, 6] = 1.0
    n = size // 4
    p = np.full((1, 32, n, n), -8.0, np.float32)
    p[0, 0, int(n * 0.2):int(n * 0.6), int(n * 0.2):int(n * 0.6)] = 8.0
    nodes = [H.make_node("ReduceSum", ["x"], ["s"], keepdims=0), H.make_node("Mul", ["s", "zero"], ["z"]),
             H.make_node("Add", ["c0", "z"], ["output0"]), H.make_node("Add", ["c1", "z"], ["output1"])]
    g = H.make_graph(nodes, "g", [H.make_tensor_value_info("x", T.FLOAT, [1, 3, size, size])],
                     [H.make_tensor_value_info("output0", T.FLOAT, [1, 300, 38]),
                      H.make_tensor_value_info("output1", T.FLOAT, [1, 32, n, n])],
                     [N.from_array(np.float32(0), "zero"), N.from_array(o0, "c0"), N.from_array(p, "c1")])
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 13)])
    m.ir_version = 8
    if names is not None:
        m.metadata_props.add(key="names", value=names)
    onnx.save(m, str(path))


def jpg(w, h):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 90, np.uint8))
    return buf.tobytes()


# ---- model-specific input size ----
def test_parse_names():
    assert D.parse_names("{0: 'bottle', 1: 'cup'}") == ["bottle", "cup"]
    assert D.parse_names("garbage(") is None and D.parse_names("") is None


@pytest.mark.parametrize("w,h", [(1280, 720), (640, 480), (450, 800)])
def test_real_onnx_480_input_names_and_polygon(tmp_path, w, h):
    p = tmp_path / "m.onnx"
    make_onnx(p)
    det = D.Detector(str(p), None, 2)
    assert det.size == 480 and det.names == ["bottle", "cup"]
    img = np.zeros((h, w, 3), np.uint8)
    _, _, ms, dets = det.detect(img, 0.35)
    assert len(dets) == 1 and dets[0]["name"] == "bottle"
    # letterbox space 0.2..0.6 of 480 -> original px
    _, r, px, py = D.letterbox(img, 480)
    d = dets[0]
    assert abs(d["x1"] - max(0, (96 - px) / r)) < 1.5 and abs(d["y2"] - min(h, (288 - py) / r)) < 1.5
    gt = np.zeros((h, w), np.uint8)
    cv2.rectangle(gt, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), 1, -1)
    assert d["poly"] and _iou(d["poly"], gt) > 0.85


def test_synthetic_ellipse_mask_mapping_at_480():
    for (w, h) in [(800, 450), (450, 800), (1280, 720)]:
        gt = np.zeros((h, w), np.uint8)
        cv2.ellipse(gt, (w // 2, h // 2), (w // 4, h // 5), 20, 0, 360, 1, -1)
        ys, xs = np.nonzero(gt)
        bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
        _, r, px, py = D.letterbox(np.zeros((h, w, 3), np.uint8), 480)
        o = np.zeros((1, 300, 38), np.float32)
        o[0, 0, :6] = [bbox[0] * r + px, bbox[1] * r + py, bbox[2] * r + px, bbox[3] * r + py, 0.9, 1]
        o[0, 0, 6] = 1.0
        protos = np.full((1, 32, 120, 120), -8.0, np.float32)
        protos[0, 0] = _proto_from_gt(gt, r, px, py, size=480)
        det = D.Detector.__new__(D.Detector)
        det.size, det.names, det.run = 480, ["a", "b"], lambda x: ([o, protos] if x.shape == (1, 3, 480, 480) else 1 / 0)
        _, _, _, dets = det.detect(np.zeros((h, w, 3), np.uint8), 0.35)
        assert dets[0]["name"] == "b" and _iou(dets[0]["poly"], gt) > 0.9, (w, h)


def test_coco_default_size_unchanged():
    assert D.Detector.size == 640


def test_unknown_class_id_gets_fallback_name():
    det = D.Detector.__new__(D.Detector)
    det.names = ["only"]
    assert det._name(0) == "only" and det._name(7) == "7"


# ---- hot reload ----
class FakeDet:
    def __init__(self, names, size=480):
        self.names, self.size = names, size


def slot_for(tmp_path, **kw):
    calls = []

    def loader(path, names, threads):
        calls.append(path)
        if "bad" in path:
            raise RuntimeError("corrupt onnx")
        return FakeDet(["bottle"] if names is None else names)
    s = CustomSlot(str(tmp_path / "active.json"), 2, loader=loader, **kw)
    return s, calls


def write_active(tmp_path, **kw):
    d = {"id": "m1", "path": "/data/models/m1/model.onnx", "classes": ["bottle"], "name": "Bottle v1", "updated": "t1"}
    d.update(kw)
    p = tmp_path / "active.json"
    tmp = tmp_path / "active.tmp"
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)
    os.utime(p, ns=(os.stat(p).st_atime_ns, os.stat(p).st_mtime_ns + len(os.listdir(tmp_path)) * 10**9))  # distinct mtime
    return d


def test_missing_file_means_no_custom(tmp_path):
    s, calls = slot_for(tmp_path)
    assert s.check() is False and s.get() is None and s.info() is None and calls == []


def test_file_appears_changes_and_unchanged_is_not_reloaded(tmp_path):
    s, calls = slot_for(tmp_path)
    write_active(tmp_path)
    assert s.check() is True and s.info()["id"] == "m1" and s.info()["name"] == "Bottle v1" and s.info()["imgsz"] == 480
    assert s.check() is False and len(calls) == 1          # same mtime: nothing to do
    write_active(tmp_path, id="m2", name="v2", updated="t2")
    assert s.check() is True and s.info()["id"] == "m2" and len(calls) == 2


def test_old_model_keeps_serving_while_new_one_loads(tmp_path):
    seen = {}
    s, _ = slot_for(tmp_path)
    write_active(tmp_path)
    s.check()
    old = s.get()
    real = s.loader

    def slow(path, names, threads):
        seen["during"] = s.get()
        return real(path, names, threads)
    s.loader = slow
    write_active(tmp_path, id="m2", updated="t2")
    s.check()
    assert seen["during"] is old and s.get() is not old and s.info()["id"] == "m2"


def test_null_id_and_deleted_file_fall_back(tmp_path):
    s, _ = slot_for(tmp_path)
    write_active(tmp_path)
    s.check()
    (tmp_path / "active.json").write_text(json.dumps({"id": None, "path": None, "classes": []}))
    assert s.check() is True and s.get() is None
    write_active(tmp_path, id="m3", updated="t3")
    assert s.check() is True and s.get() is not None
    os.remove(tmp_path / "active.json")
    assert s.check() is True and s.get() is None


def test_invalid_json_and_failed_load_keep_serving_without_custom(tmp_path):
    s, calls = slot_for(tmp_path, retry_s=30)
    write_active(tmp_path)
    s.check()
    (tmp_path / "active.json").write_text("{not json")
    os.utime(tmp_path / "active.json", ns=(1, 2 * 10**18))
    assert s.check() is True and s.get() is None and "unreadable" in s.error
    write_active(tmp_path, id="bad", path="/data/models/bad/model.onnx", updated="t9")
    s.check(now=100)
    assert s.get() is None and "corrupt" in s.error
    n = len(calls)
    assert s.check(now=110) is False and len(calls) == n          # unchanged bad file: no retry storm...
    s.check(now=131)
    assert len(calls) == n + 1                                      # ...but retried after retry_s
    write_active(tmp_path, id="m4", updated="t4")                 # fixed file recovers
    assert s.check() is True and s.info()["id"] == "m4" and s.error is None


def test_classes_fall_back_to_active_json_when_onnx_has_no_names(tmp_path):
    s = CustomSlot(str(tmp_path / "active.json"), 2, loader=lambda p, n, t: FakeDet(None))
    write_active(tmp_path, classes=["cup", "pen"])
    s.check()
    assert s.info()["classes"] == ["cup", "pen"]


# ---- server wiring ----
def test_exclude_is_per_model():
    assert server.effective_exclude("fast", {0}) == {0}
    assert server.effective_exclude("accurate", {0, 5}) == {0, 5}
    assert server.effective_exclude("custom", {0}) == frozenset()


def test_custom_unavailable_replies_error_and_never_raises(monkeypatch):
    monkeypatch.setattr(server, "custom", CustomSlot("/nonexistent/active.json", 1))
    assert server.infer("custom", jpg(64, 48), 0.3) == {"error": "custom model unavailable"}


def test_custom_infer_ignores_coco_exclude_and_reports_model(monkeypatch, tmp_path):
    p = tmp_path / "m.onnx"
    make_onnx(p, cls=0)
    slot = CustomSlot(str(tmp_path / "active.json"), 2)
    write_active(tmp_path, path=str(p), classes=["bottle", "cup"])
    assert slot.check() is True
    monkeypatch.setattr(server, "custom", slot)
    res = server.infer("custom", jpg(640, 480), 0.3, {0})   # {0} = "hide persons" from the page: class 0 here is the bottle
    assert res["model"] == "custom" and res["model_id"] == "m1" and res["classes"] == 2
    assert [d["name"] for d in res["dets"]] == ["bottle"] and res["dets"][0]["poly"]


class _Conn:
    def respond(self, status, body):
        class R:
            headers = {}
        r = R()
        r.status, r.body, r.headers = status, body, {}
        return r


class _Req:
    def __init__(self, path):
        self.path = path


def test_info_endpoint(monkeypatch, tmp_path):
    slot, _ = slot_for(tmp_path)
    monkeypatch.setattr(server, "custom", slot)
    r = server.health(_Conn(), _Req("/info"))
    assert json.loads(r.body) == {"custom": None} and r.headers["Content-Type"] == "application/json"
    write_active(tmp_path)
    slot.check()
    j = json.loads(server.health(_Conn(), _Req("/info")).body)
    assert j["custom"]["id"] == "m1" and j["custom"]["classes"] == ["bottle"] and j["custom"]["imgsz"] == 480


def test_log_filter_drops_plain_http_200_handshake_noise():
    import logging
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response
    flt = server._DropProbeNoise()

    def rec(exc):
        return logging.LogRecord("x", 40, "f", 1, "m", None, (type(exc), exc, None))
    assert flt.filter(rec(InvalidStatus(Response(200, "OK", None, b"{}")))) is False
    assert flt.filter(rec(InvalidStatus(Response(500, "x", None, b"")))) is True
    assert flt.filter(rec(EOFError())) is False and flt.filter(rec(ValueError("real"))) is True
