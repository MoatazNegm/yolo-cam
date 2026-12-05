"""Build a single-class pseudo-labelled seg dataset from a video using a COCO seg model (measurement helper).
usage: python make_pseudo_dataset.py video.mp4 out_dir coco_class_id name n_train n_val"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

video, out, cid, name, ntr, nva = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
model = YOLO("/weights/yolo26s-seg.pt")
cap = cv2.VideoCapture(video)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
step = max(1, len(frames) // (ntr + nva + 10))
kept = 0
split_list = []
for i in range(0, len(frames), step):
    r = model.predict(frames[i], imgsz=640, conf=0.4, classes=[cid], device="cpu", verbose=False)[0]
    if r.masks is None or len(r.masks.xyn) == 0:
        continue
    lines = []
    for poly in r.masks.xyn:
        if len(poly) >= 3:
            lines.append("0 " + " ".join(f"{x:.5f} {y:.5f}" for x, y in poly))
    if not lines:
        continue
    split_list.append((frames[i], lines))
print("labelled frames:", len(split_list), "of", len(frames))
val_idx = set(range(0, len(split_list), max(1, len(split_list) // nva)))
tr = va = 0
for j, (img, lines) in enumerate(split_list):
    sp = "val" if j in val_idx and va < nva else "train"
    if sp == "train" and tr >= ntr:
        continue
    (out / "images" / sp).mkdir(parents=True, exist_ok=True)
    (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / sp / f"{j:04d}.jpg"), img)
    (out / "labels" / sp / f"{j:04d}.txt").write_text("\n".join(lines))
    tr += sp == "train"; va += sp == "val"
(out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: {name}\n")
print("train", tr, "val", va)
