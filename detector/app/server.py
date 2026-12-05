from http import HTTPStatus
import asyncio, json, logging, math, os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus
from coco import COCO_NAMES
from detector import Detector
from custom import CustomSlot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("detector")


class _DropProbeNoise(logging.Filter):
    """Healthcheck opens and closes a bare TCP connection; websockets logs that as a failed handshake."""

    def filter(self, record):
        ei = record.exc_info
        if ei and isinstance(ei[1], EOFError):
            return False
        # plain HTTP answers (GET /info, /health) are served through process_request; websockets logs them as a failed handshake
        if ei and isinstance(ei[1], InvalidStatus) and getattr(getattr(ei[1], "response", None), "status_code", 0) == 200:
            return False
        return True


logging.getLogger("websockets.server").addFilter(_DropProbeNoise())
MODELS = {"fast": "/models/fast.onnx", "accurate": "/models/accurate.onnx"}
THREADS = os.cpu_count() or 4
dets = {}
custom = CustomSlot(os.environ.get("ACTIVE_JSON", "/data/models/active.json"), THREADS)
POLL_S = 2.0
loader_pool = ThreadPoolExecutor(1)  # model (re)loads never block the inference thread
pool = ThreadPoolExecutor(1)  # one inference at a time -> all cores go to one frame


def health(conn, request):
    if request.path == "/info":   # gateway: /api/detector/info
        resp = conn.respond(HTTPStatus.OK, json.dumps({"custom": custom.info()}) + "\n")
        resp.headers["Content-Type"] = "application/json"
        resp.headers["Cache-Control"] = "no-store"
        return resp
    if request.path == "/health":
        if len(dets) == len(MODELS):
            return conn.respond(HTTPStatus.OK, "ok\n")
        return conn.respond(HTTPStatus.SERVICE_UNAVAILABLE, "loading\n")
    return None


MAX_SIDE = 4096          # reject absurd resolutions before decoding
MAX_PIXELS = 16_000_000


def jpeg_size(data):
    """Return (w, h) from JPEG SOF header without decoding, or None if not a parseable JPEG."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return (data[i + 7] << 8 | data[i + 8], data[i + 5] << 8 | data[i + 6])
        i += 2 + (data[i + 2] << 8 | data[i + 3])
    return None


def parse_conf(value, prev):
    """Clamp a client conf to [0.01, 0.99]; non-numeric or non-finite (NaN/inf) values keep the previous one."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return prev
    return min(max(v, 0.01), 0.99) if math.isfinite(v) else prev


def effective_exclude(model, exclude):
    """The page's exclude list holds COCO ids (persons=0); it means nothing for a custom model."""
    return exclude if model in MODELS else frozenset()


def infer(model, data, conf, exclude=frozenset()):
    try:
        return _infer(model, data, conf, exclude)
    except Exception:
        log.exception("inference failed")
        return {"error": "inference failed"}


def _infer(model, data, conf, exclude):
    size = jpeg_size(data) if data else None
    if size is None or size[0] < 1 or size[1] < 1:
        return {"error": "bad image"}
    if max(size) > MAX_SIDE or size[0] * size[1] > MAX_PIXELS:
        return {"error": "image too large"}
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "bad image"}
    if model == "custom":
        cur = custom.get()   # one read: a hot reload swapping mid-request cannot mix detector and info
        if cur is None:
            return {"error": "custom model unavailable"}
        w, h, ms, d = cur[0].detect(img, conf, frozenset())
        return {"w": w, "h": h, "ms": round(ms, 1), "model": "custom", "model_id": cur[1]["id"],
                "classes": len(cur[1]["classes"]), "dets": d}
    w, h, ms, d = dets[model].detect(img, conf, effective_exclude(model, exclude))  # exclusion applied before mask work
    return {"w": w, "h": h, "ms": round(ms, 1), "model": model, "dets": d}


async def handler(ws):
    cfg = {"model": "fast", "conf": 0.35, "exclude": set()}
    loop = asyncio.get_running_loop()
    try:
        async for msg in ws:
            if isinstance(msg, str):
                try:
                    m = json.loads(msg)
                    if isinstance(m, dict) and m.get("type") == "config":
                        if m.get("model") in MODELS or m.get("model") == "custom":
                            cfg["model"] = m["model"]
                        if "conf" in m:
                            cfg["conf"] = parse_conf(m["conf"], cfg["conf"])
                        if isinstance(m.get("exclude"), list):
                            cfg["exclude"] = {int(i) for i in m["exclude"][:80]}
                except (ValueError, TypeError):
                    pass
                continue
            res = await loop.run_in_executor(pool, infer, cfg["model"], msg, cfg["conf"], cfg["exclude"])
            await ws.send(json.dumps(res))
    except ConnectionClosed:
        pass  # client went away (tab closed / network drop): not an error


async def watch_custom():
    loop = asyncio.get_running_loop()
    while True:
        try:
            await loop.run_in_executor(loader_pool, custom.check)
        except Exception:  # noqa: BLE001
            log.exception("custom model poll failed")
        await asyncio.sleep(POLL_S)


async def main():
    for k, p in MODELS.items():
        dets[k] = Detector(p, COCO_NAMES, THREADS)
        log.info("loaded %s (%s) threads=%d", k, p, THREADS)
    watcher = asyncio.create_task(watch_custom())
    async with serve(handler, "0.0.0.0", 8765, process_request=health, max_size=8 * 2**20):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
