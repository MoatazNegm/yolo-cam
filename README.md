# yolo-cam

Browser webcam -> YOLO26 object detection (CPU, ONNX Runtime) with boxes + names drawn on an overlay canvas.

## Run / stop
- Windows: `.\up.ps1` (picks a random free port, writes it to `.env`, builds, waits for healthy, prints URL). Stop: `.\down.ps1`
- Linux: `./up.sh` / `./down.sh`
- Plain `docker compose up -d --build` uses port 18080 if `.env` has no PORT. Only `127.0.0.1:PORT` is published.
- First build downloads torch/ultralytics (export stage, not shipped) and takes a while.

## Architecture
- **gateway** (caddy:2): serves `gateway/web` (plain HTML/JS, no CDN) and proxies `/ws` to the detector.
- **detector** (python:3.11-slim + onnxruntime/numpy/opencv-headless/websockets): loads `fast.onnx` (yolo26n) and `accurate.onnx` (yolo26s). Models are exported to ONNX (640, NMS-free end-to-end head, output [1,300,6]) in a throwaway build stage. Raw [4+nc,anchors] output is also supported (decode + NMS).
- Protocol: client sends JSON `{"type":"config","model":"fast|accurate","conf":0.35}` and binary JPEG frames, one at a time (next frame after each reply). Server replies `{w,h,ms,model,dets:[{x1,y1,x2,y2,conf,cls,name}]}` in original pixels.
- Internal network, read-only root FS, tmpfs, detector mem limit 2g, healthchecks, restart unless-stopped.

## Switching models
Change `FAST_WEIGHTS` / `ACCURATE_WEIGHTS` build args in `detector/Dockerfile` (e.g. yolo11n.pt / yolo11s.pt), then rebuild. Live switching is the Fast/Accurate buttons.

## Tests
`docker build --target test ./detector` (pytest, not in runtime image). E2E/benchmark: `python tests/e2e.py <port>` (needs `websockets`).

## Troubleshooting
- Camera blocked: allow it in the browser; use **http://localhost:PORT** (secure context), not a LAN IP.
- "No camera" / "in use": close other apps using the webcam.
- Docker hangs on Windows: use the `fix-docker-service` skill.

## Moving to Linux
Nothing Windows-specific. `docker buildx build --platform linux/amd64 ./detector` if building elsewhere. The camera is captured by the browser, so no /dev/video mapping. For a GPU, swap to onnxruntime-gpu and a CUDA provider (not included).

## Instance segmentation (exact outlines)

The detector uses Ultralytics YOLO26 **segmentation** models (`yolo26n-seg` = Fast, `yolo26s-seg` = Accurate), exported to ONNX at build time (no torch/ultralytics in the runtime image). The overlay outlines each object along its mask boundary instead of a rectangle; the header has an **Outline: Exact / Box** switch.

- Server: mask = sigmoid(coeffs x prototypes), cropped to the detection box, bilinearly upsampled with the letterbox undone, thresholded at 0.5, largest external contour, simplified (<= 120 points). Max 40 detections per frame get a polygon; excluded classes (e.g. persons) are dropped before any mask work.
- Protocol: each detection gains `"poly": [[x,y],...]` in original frame pixels, or `null` (no valid contour / not in top 40 / box-only model). Boxes are still sent; the UI falls back to the rectangle when `poly` is null.
- Tradeoff: seg models are slower than box-only ones (bigger head + mask decoding); expect roughly 1.3-2x the latency on CPU.
- Box-only models: build with `docker compose -p yolo-cam build --build-arg FAST_WEIGHTS=yolo26n.pt --build-arg ACCURATE_WEIGHTS=yolo26s.pt` (or edit the ARG defaults in detector/Dockerfile). Detections then have `"poly": null`.

## Stability (temporal tracker)

Header select **Stability**: Off / Low / Medium (default) / High. Off = raw per-reply drawing. Otherwise `gateway/web/tracker.js` (client-side only) smooths the overlay:

- **Hysteresis**: the browser asks the server for a lower confidence (`slider x low-factor`, min 0.05). An object is shown only once its track has enough hits in its last 3 frames (1/2/3 for Low/Medium/High) and smoothed confidence >= slider; it stays shown while smoothed confidence >= slider x 0.75/0.6/0.5. The slider is therefore still the "show" threshold.
- Greedy IoU association, decayed class voting (label switches only if another class leads by 30%), EMA confidence.
- Coasting: a missed object keeps being drawn, fading out, for 250/500/900 ms; re-detection revives it.
- Box and 64-point resampled polygon are smoothed with time-based EMA (tau 50/90/150 ms, faster on large motion) and redrawn every animation frame.
- Model change / camera stop resets tracks. Choice is saved in localStorage.

JS tests (no npm): `docker run --rm -v ${PWD}/gateway:/g:ro node:22-alpine node --test /g/tests/tracker.test.js`

## Debug / replay (flicker analysis)
Open `http://localhost:<PORT>/?debug=1`: a small overlay shows raw detections, shown tracks and overlay transitions/min, plus a **Record 20s** button that downloads `yolo-cam-rec-*.json` (raw WebSocket replies with timestamps and the slider/model/stability settings). Replay a recording through the tracker offline (metrics: visibility transitions raw vs tracked, track churn, duplicates, label flips, jitter, lag, presence):

```powershell
docker run --rm -v C:\Users\moata\yolo-cam\gateway:/g:ro -v <folder-with-recording>:/r:ro node:22-alpine node /g/tests/eval/replay.js /r/yolo-cam-rec-123.json
```
Options: `--stab low|medium|high`, `--thr 0.35,0.5`, `--ex 0|none|both`, `--tracker <path>` to compare another tracker.js. `gateway/tests/eval/rec.py` records a video file through the live detector the same way (python + cv2 + websockets; see its header).

## Teach the app new objects (Train tab)
Record an object, click once to outline it, let SAM2 label the rest, train locally on CPU and activate the custom model. Contract and API: [docs/train-spec.md](docs/train-spec.md); measured CPU speeds: [docs/train-benchmark.md](docs/train-benchmark.md).

## Agent skill
`skills/yolo-cam-train/SKILL.md` is the project skill used while building the Train feature (architecture, file map, rebuild rules, pitfalls). To use it, copy the folder into your agent's skills directory.

## Licensing note
This project's own code is released under the [MIT License](LICENSE).

The detector and trainer images install [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and download Ultralytics and SAM2 model weights at build time. Those components keep their own licenses and are not covered by the MIT license above. Review them before redistributing the images.

