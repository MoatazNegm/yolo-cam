"""Training-time estimator based on the latest benchmark (/data/benchmark.json)."""
import math

from .util import read_json

# Conservative defaults when never measured: seconds per training image at imgsz 640 on this class of CPU (see docs/train-benchmark.md)
DEFAULT_SEC_PER_IMG_640 = 1.0
DEFAULT_EPOCH_OVERHEAD_PER_VAL_IMG = 0.25


def load_benchmark(cfg):
    b = read_json(cfg.benchmark)
    return b if b and b.get("rows") else None


def estimate(cfg, images: int, epochs: int, imgsz: int, batch: int, val_images: int | None = None) -> dict:
    images, epochs, batch = max(1, images), max(1, epochs), max(1, batch)
    val_images = max(4, round(images * 0.2)) if val_images is None else val_images
    b = load_benchmark(cfg)
    iters = math.ceil(images / batch)
    note = None
    if b:
        rows = b["rows"]
        exact = [r for r in rows if r["imgsz"] == imgsz and r["batch"] == batch]
        if exact:
            r = exact[0]
            spi, basis, over = r["sec_per_iter"], "exact", r.get("overhead_per_val_img", DEFAULT_EPOCH_OVERHEAD_PER_VAL_IMG)
        else:
            r = min(rows, key=lambda r: (abs(r["imgsz"] - imgsz) / 640 + abs(r["batch"] - batch) / 8))
            spi = r["sec_per_iter"] / r["batch"] * batch * (imgsz / r["imgsz"]) ** 2
            over = r.get("overhead_per_val_img", DEFAULT_EPOCH_OVERHEAD_PER_VAL_IMG) * (imgsz / r["imgsz"]) ** 2
            basis = f"scaled from imgsz={r['imgsz']} batch={r['batch']}"
        measured = True
        note = f"benchmark of {b.get('created')}"
    else:
        spi = DEFAULT_SEC_PER_IMG_640 * batch * (imgsz / 640) ** 2
        over = DEFAULT_EPOCH_OVERHEAD_PER_VAL_IMG * (imgsz / 640) ** 2
        measured, basis = False, "conservative default (no benchmark run yet)"
    sec_epoch = iters * spi + val_images * over + 2.0
    total = sec_epoch * epochs
    return {"measured": measured, "basis": basis, "note": note, "images": images, "val_images": val_images,
            "epochs": epochs, "imgsz": imgsz, "batch": batch, "iters_per_epoch": iters,
            "sec_per_iter": round(spi, 3), "sec_per_epoch": round(sec_epoch, 1),
            "seconds_total": round(total), "minutes_total": round(total / 60, 1)}
