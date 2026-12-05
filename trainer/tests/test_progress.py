from app.progress import Tracker


def test_pct_and_eta_math():
    t = Tracker(alpha=0.5)
    t.start(100.0, epochs=4, batches=10)
    assert t.snapshot(100.0)["pct_total"] == 0 and t.snapshot(100.0)["eta_s"] is None
    now = 100.0
    for b in range(1, 11):
        now += 2.0
        t.batch(now, 1, b, loss={"box": 2.0})
    s = t.snapshot(now)
    assert s["pct_total"] == 25.0 and abs(s["it_per_s"] - 0.5) < 1e-6
    assert s["eta_s"] == 3 * 20   # 3 epochs left at 2 s/batch (batch-based, no epoch sample yet)
    t.epoch_end(now, 1, metrics={"mAP50_box": 0.2}, fitness=0.2, best_fitness=0.2, best_epoch=1)
    assert t.snapshot(now)["sec_per_epoch"] == 20.0
    assert t.snapshot(now)["eta_s"] == 60.0
    assert t.p["history"][0]["epoch"] == 1


def test_ema_smoothing_and_completion():
    t = Tracker(alpha=0.5)
    t.start(0.0, 2, 1)
    t.epoch_end(10.0, 1)
    t.epoch_end(30.0, 2)
    assert t.p["sec_per_epoch"] == 15.0
    t.finish(30.0, ok=True)
    s = t.snapshot(30.0, running=False)
    assert s["pct_total"] == 100.0 and s["eta_s"] == 0.0


def test_time_limit_caps_eta_and_early_stop_flag():
    t = Tracker()
    t.start(0.0, 50, 10, time_hours=0.01, patience=5)
    t.epoch_end(100.0, 1, best_fitness=0.1, best_epoch=1)
    s = t.snapshot(100.0)
    assert s["eta_s"] <= s["time_limit"]["remaining_s"] <= 36
    t.epoch_end(200.0, 7, best_fitness=0.1, best_epoch=1, stop=True)
    assert t.p["early_stop"]["stopped"] and t.p["early_stop"]["epochs_without_improvement"] == 6


def test_resume_replaces_replayed_epoch_in_history():
    t = Tracker()
    t.start(0.0, 5, 2)
    for e in (1, 2, 3):
        t.epoch_end(float(e), e)
    t.epoch_end(10.0, 3, metrics={"x": 1})
    assert [r["epoch"] for r in t.p["history"]] == [1, 2, 3]
