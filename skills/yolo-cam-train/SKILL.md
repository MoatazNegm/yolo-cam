---
name: yolo-cam-train
description: Work on the yolo-cam "teach the app new objects" feature - the trainer container (FastAPI job framework, YOLO26-seg CPU training, ONNX export, model registry, SAM2 labelling in later phases). Use when editing C:\Users\moata\yolo-cam\trainer, docs/train-spec.md, the Train tab, or the detector custom-model integration.
---
# yolo-cam trainer (phases 1-3 done)
Contract: `C:\Users\moata\yolo-cam\docs\train-spec.md` (APIs, /data layout, detector + UI contract; marks P1/P2/P3). Numbers: `docs/train-benchmark.md`.

## Architecture
- Compose project `yolo-cam`: detector (onnxruntime, ro fs), gateway (caddy, only published port 127.0.0.1:${PORT}), **trainer** (no ports, 4 GB, 6 CPUs, named volume `yolo-data` rw; detector gets it ro at /data).
- `trainer/app/main.py` = light FastAPI (NO torch/ultralytics imports, a test enforces it). Heavy jobs = subprocess `python -m app.worker <kind> <job_dir>` in its own process group; events as lines `@@EV {json}` on stdout; `jobs.py` applies them via `progress.Tracker`, persists `/data/jobs/<id>/state.json`, one job at a time, restart => `interrupted`, train resumes from last.pt.
- New heavy job type: add `run_<kind>` in worker.py + dispatch in `main()`, emit `state/phase/bench_progress/done/error` events, add an endpoint that calls `jm.start(kind, params)`.

## File map (trainer/)
Dockerfile (stages: base -> test (pytest) -> runtime; weights baked in /weights), app/{main,jobs,progress,worker,registry,dataset,estimate,resources,config,util}.py, tests/ (fake_worker.py stands in for the worker), tools/{make_pseudo_dataset,bench_sam}.py.

## Run tests / rebuild safely
- Tests: `docker build --target test -t yolo-cam-trainer-test:tmp C:\Users\moata\yolo-cam\trainer` (runs pytest at build), then `docker rmi yolo-cam-trainer-test:tmp`. Faster loop: mount the source into a built base image and run `python -m pytest -q tests`.
- Deploy: `cd C:\Users\moata\yolo-cam; docker compose -p yolo-cam up -d --build [trainer]` (keeps PORT from .env). **Never run up.ps1 in dev, never docker prune**, touch only yolo-cam* resources. Long builds (first trainer build is several GB/10+ min): bash run_in_background + poll task_output.
- Other suites: `docker run --rm -v C:\Users\moata\yolo-cam\gateway:/g:ro node:22-alpine node --test /g/tests/tracker.test.js`; detector: `docker build --target test` in detector/.
- Recreating the trainer container kills a running job (it becomes `interrupted`; resume works).

## Conventions
JSON errors `{"error":...}`; atomic JSON writes (util.write_json_atomic); ids `[A-Za-z0-9._-]`; models only contain the user's classes; export always `format=onnx, imgsz=<train imgsz>, nms=False, simplify=True`.

## Pitfalls learned
- Caddy needs cap_add NET_BIND_SERVICE (file capability) even when cap_drop ALL; gateway has no trainer dependency on purpose.
- read_only rootfs: ultralytics needs writable settings dir => YOLO_CONFIG_DIR=/tmp/Ultralytics (tmpfs); plots=False avoids font download; weights are loaded by absolute path from /weights (no network at runtime); only /data and /tmp are writable. Named volume gets uid 10001 from the image's /data.
- Ultralytics 8.4: `trainer.tloss` is a dict (not tensor); loss keys include l1, sem; final validation re-fires on_fit_epoch_end (epoch > epochs) - ignore it.
- tqdm bars and event lines share one pipe: emit with leading newline and parse `@@EV` anywhere in the line; drop bars from log tail.
- Exported ONNX input size = training imgsz (not 640): detector must read it from the model.
- docker cp into the read_only container only works for volumes (/data), not rootfs.
- Windows PowerShell 5.1: no && ||; quote carefully; multi-line python -c strings break - write a script file and docker cp it.
- SAM2VideoPredictor: imgsz 512 is ~4.5x faster than 1024 (0.87 vs 4.1 s/frame on this CPU).
- (P3) Web UI: gateway/web/{trainlib,train-api,train-charts,train,train-record,train-label,train-train}.js + train.css; Node tests: `docker run --rm -v <repo>\gateway:/g:ro node:22-alpine node --test /g/tests/tracker.test.js /g/tests/trainlib.test.js` (pass FILES, a directory arg fails). Gateway bakes web/ into the image => `docker compose -p yolo-cam up -d --build gateway` after every JS/CSS change.
- (P3) Existing style.css has a global `canvas{position:absolute;...}` rule: any new canvas needs an explicit `position:static`. Native `el.append(null)` prints "null": use TrainUI.put / h().
- (P3) Detector /info is a plain HTTP answer via process_request: websockets logs it as a failed handshake unless filtered (done in _DropProbeNoise).
- (P3) E2E harness: C:\Users\moata\.minimax\scratchpads\yolo-cam-verify\{cdp_h.py,p3_s*.py} (headless Chrome :9556, fake camera from p3_frames via p3_srv.py :9777, venv python). `Runtime.evaluate` of a DOM element returns {} (falsy): wrap in !!(). Page.addScriptToEvaluateOnNewDocument is per-CDP-session: re-register in every script. Do not pipe long-running python through Out-String in a bash call (no live output) - run it with Start-Process -RedirectStandardOutput.
- (P3) Benchmark.json: a UI benchmark overwrites it; back it up with docker cp from /data first and restore after tests.
