"""Stands in for app.worker in tests: argv = kind jdir [--resume]. Behaviour via env FAKE_MODE."""
import json, os, subprocess, sys, time
from pathlib import Path

def emit(**kw): print("@@EV " + json.dumps(kw), flush=True)

jdir = Path(sys.argv[2]); mode = os.environ.get("FAKE_MODE", "ok")
child = subprocess.Popen(["sleep", "120"])
(jdir / "child.pid").write_text(str(child.pid))
emit(ev="state", state="preparing", phase="fake")
emit(ev="start", epochs=2, batches=2, train_images=4, val_images=2)
if mode == "hang":
    emit(ev="batch", epoch=1, batch=1, batches=2, loss={"box": 1.0})
    time.sleep(120)
print('tqdm bar text 50%\x1b[K@@EV ' + json.dumps({"ev": "phase", "phase": "event glued to bar text"}), flush=True)   # shared pipe: no newline before the event
for e in (1, 2):
    emit(ev="epoch_start", epoch=e, epochs=2)
    for b in (1, 2):
        emit(ev="batch", epoch=e, batch=b, batches=2, loss={"box": 1.0 / e}, lr=0.01)
    emit(ev="epoch_end", epoch=e, epochs=2, metrics={"mAP50_box": 0.1 * e}, loss={"box": 0.5}, fitness=0.1 * e, best_fitness=0.1 * e, best_epoch=e)
child.kill()
if mode == "fail":
    print("boom"); sys.exit(1)
emit(ev="done", result={"ok": True})
