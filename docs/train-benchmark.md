# Phase 1 measurements (CPU, ARM64, Docker Desktop VM 8 CPUs / ~8 GB)

**Conditions:** all numbers measured on 2026-12-05 **while the other ~13 containers kept running** (yolo-cam detector/gateway idle, others as usual), trainer limited to 4 GB / 6 CPUs, torch threads 6, ultralytics 8.4.226, torch 2.15 CPU aarch64. Single runs, no repeats: expect +-20 % noise (416/8 came out slower than 480/8 for that reason).

## 1. SAM2 / fallback (ultralytics SAM, `sam2.1_t.pt`, `mobile_sam.pt`, device cpu, bottle.mp4 640x360, first 60 frames, 1 seed point)
| Test | Result |
|---|---|
| SAM2-tiny single image, point prompt, input 640x360 | first call 1.57 s, warm median 1.96 s |
| same, input 640x480 | first 1.57 s, warm median 1.53 s (model resizes to 1024 internally; ~1.5-2 s regardless of input size) |
| SAM2VideoPredictor propagation, imgsz 1024 (default), 60 frames | 4.08 s/frame median (4.04 mean), first frame 3.6 s, total 242 s; 60/60 non-empty masks; peak RSS 1.64 GB |
| SAM2VideoPredictor propagation, **imgsz 512** | **0.87 s/frame median** (0.95 mean), first frame 1.4 s, total 57 s; 60/60 non-empty masks; peak RSS 1.64 GB (peak of the whole process, set by the 1024 run) |
| MobileSAM, box prompt re-seeded from previous mask bbox, 1024 internal | 1.10 s/frame median (30 frames), 30/30 masks, no temporal memory |
Mask *quality* (IoU vs ground truth) was not measured; "non-empty" is not "correct". Verify visually in phase 2 (esp. imgsz 512).
**Recommendation:** SAM2-tiny for the interactive seed (~1.5-2 s per click, acceptable). Propagation with SAM2VideoPredictor at imgsz 512 (~1 min per 60 frames, memory-based tracking so it survives rotation/occlusion better than re-seeded boxes); fall back to 1024 only for tiny objects. MobileSAM is not faster than SAM2@512, so it is only a fallback if SAM2 fails to load. Run labelling jobs with training stopped (they share the 6 threads).

## 2. Training speed (yolo26n-seg, freeze 10, workers 2, cache=ram, 3 epochs, synthetic 32-image set, other containers running)
| imgsz | batch | s/iter | s/epoch (32 imgs, measured) | peak RSS main+worker (MB) | peak cgroup sampled (MB) |
|---|---|---|---|---|---|
| 640 | 4 | 2.58 | 22.5 | 1652 + 394 | 1571 |
| 640 | 8 | 5.67 | 24.8 | 2611 + 394 | 1546 |
| 480 | 4 | 1.04 | 10.4 | 1189 + 394 | 1385 |
| 480 | 8 | 2.04 | 9.2 | 1735 + 394 | 1609 |
| 416 | 4 | 0.88 | 8.7 | 1071 + 394 | 1397 |
| 416 | 8 | 1.98 | 9.4 | 1456 + 394 | 1567 |
s/iter does not depend on image content. Memory estimator uses max(sampled cgroup, RSS + 2 x worker RSS).
**Extrapolation: minutes for 60 epochs** (iters x s/iter + 20% val images x ~0.2 s + 2 s per epoch; real runs with auto-stop/patience 15 are usually shorter):
| imgsz / batch | 100 imgs | 200 imgs | 400 imgs |
|---|---|---|---|
| 640 / 4 | 71 | 140 | 278 |
| 640 / 8 | 81 | 155 | 307 |
| 480 / 4 | 33 | 64 | 127 |
| 480 / 8 | 31 | 58 | 114 |
| 416 / 4 | 28 | 54 | 107 |
| 416 / 8 | 31 | 59 | 116 |
Cross-check: real 100-train/20-val bottle pseudo dataset (labels from the shipped seg model), imgsz 480 batch 8: 23 s/epoch idle trainer (formula says 31 s), 34-35 s/epoch while the live detector was being hit (EMA), peak RSS 1.98 GB.
**Recommendation:** default imgsz 480, batch 8, epochs 60 with patience 15 (small datasets converge in far fewer epochs; the 3-epoch run already reached mask mAP50-95 0.88 on its pseudo val set - optimistic because train/val are frames of the same clip). 640 costs 2-3x for little gain on this task.

## 3. End-to-end proof (3 epochs, imgsz 480, batch 8, pseudo bottle dataset 100/20)
Total 123 s incl. ONNX export (19 s); `model.onnx` 11.1 MB; inputs `images [1,3,480,480]`, outputs `output0 [1,300,38]`, `output1 [1,32,120,120]` (shipped: 640 / `[1,32,160,160]`); metadata `names={0:'bottle'}`, `imgsz=[480,480]`, `task=segment`. Loaded with onnxruntime inside the detector image and decoded with the detector's own `decode/unletterbox/masks_to_polys` (SIZE set to 480): works (bus.jpg gives 3 class-0 boxes with polygons - false positives of a 3-epoch model, decoding is what matters). The detector must therefore honour the model input size (see train-spec 5.3). Cancel (process group) and resume-from-last.pt were also run on real training (4/4 epochs, history 1-4).

## 4. Live detector slowdown while training (20 frames bus.jpg via gateway ws, sequential; median round trip)
| Model | idle | during training (480/8, workers 2) | change |
|---|---|---|---|
| fast | 130-134 ms (server 116-118) | 196 ms (server 165) | +~50 % |
| accurate | 232-240 ms (server 214-223) | 349 ms (server 301) | +~50 % |
First-frame warm-up outliers (~1-1.5 s) appear in p95/max both idle and loaded. Detector stays usable (<0.4 s/frame) but training takes the CPUs: ~35 s/epoch vs 23 s.
