from app import resources


def test_preflight_refuses_when_memory_short(cfg, monkeypatch):
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 1000.0)
    r = resources.preflight(cfg, 640, 16)
    assert not r["ok"] and "exceeds free memory" in r["errors"][0]
    assert resources.preflight(cfg, 640, 16, force=True)["ok"]
    monkeypatch.setattr(resources, "free_memory_mb", lambda: 8000.0)
    ok = resources.preflight(cfg, 480, 8)
    assert ok["ok"] and not ok["warnings"] and ok["measured"] is False


def test_mem_estimate_scales_and_uses_benchmark():
    assert resources.train_mem_estimate_mb(640, 8) > resources.train_mem_estimate_mb(416, 4)
    b = {"rows": [{"imgsz": 640, "batch": 8, "peak_cgroup_mb": 2700}]}
    assert 2600 < resources.train_mem_estimate_mb(640, 8, b) < 2800
