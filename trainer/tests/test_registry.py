import json
import threading

import pytest

from app import registry


def mk(cfg, mid, created, classes=("a",)):
    d = cfg.models / mid
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"onnx")
    (d / "meta.json").write_text(json.dumps({"id": mid, "name": mid, "classes": list(classes), "created": created, "imgsz": 480}))


def test_activate_and_back_to_coco(cfg):
    mk(cfg, "m1", "2026-01-01")
    a = registry.set_active(cfg, "m1")
    assert a["id"] == "m1" and a["path"].endswith("m1/model.onnx") and a["classes"] == ["a"]
    assert json.loads(cfg.active_json.read_text())["id"] == "m1"
    assert registry.set_active(cfg, None)["id"] is None
    assert json.loads(cfg.active_json.read_text())["path"] is None
    with pytest.raises(registry.NotFound):
        registry.set_active(cfg, "nope")


def test_active_json_atomic_under_concurrent_readers(cfg):
    mk(cfg, "m1", "1"); mk(cfg, "m2", "2", classes=("a", "b"))
    stop, bad = threading.Event(), []

    def reader():
        while not stop.is_set():
            try:
                d = json.loads(cfg.active_json.read_text())
                assert "id" in d
            except FileNotFoundError:
                pass
            except Exception as e:      # partial JSON would land here
                bad.append(e)
    registry.set_active(cfg, "m1")
    ts = [threading.Thread(target=reader) for _ in range(3)]
    [t.start() for t in ts]
    for i in range(300):
        registry.set_active(cfg, "m1" if i % 2 else "m2")
    stop.set(); [t.join() for t in ts]
    assert not bad
    assert not [p for p in cfg.models.iterdir() if p.name.endswith(".tmp")]


def test_retention_keeps_newest_and_active(cfg):
    for i in range(1, 9):
        mk(cfg, f"m{i}", f"2026-01-0{i}")
    registry.set_active(cfg, "m1")           # oldest but active
    removed = registry.prune(cfg, keep=5)
    left = {m["id"] for m in registry.list_models(cfg)}
    assert left == {"m8", "m7", "m6", "m5", "m4", "m1"} and set(removed) == {"m2", "m3"}


def test_cannot_delete_active(cfg):
    mk(cfg, "m1", "1"); mk(cfg, "m2", "2")
    registry.set_active(cfg, "m1")
    with pytest.raises(registry.Conflict):
        registry.delete_model(cfg, "m1")
    registry.delete_model(cfg, "m2")
    assert [m["id"] for m in registry.list_models(cfg)] == ["m1"]
    with pytest.raises(registry.NotFound):
        registry.get_model(cfg, "../x")
