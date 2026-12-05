"""Hot-reloadable custom (user-trained) model slot.

The trainer publishes /data/models/active.json (atomic rename). `CustomSlot.check()` is cheap (one stat) and is called
every ~2 s from a background thread; on change the new ONNX is loaded in that thread and swapped in atomically, so the
old model keeps serving until the new one is ready. Any problem leaves the slot empty (never raises).
"""
import json, logging, os, threading, time

log = logging.getLogger("detector")
RETRY_S = 30.0   # a failed load for an unchanged file is retried this rarely


def _default_loader(path, names, threads):
    from detector import Detector
    return Detector(path, names, threads)


class CustomSlot:
    def __init__(self, active_path, threads, loader=None, retry_s=RETRY_S):
        self.active_path = active_path
        self.threads = threads
        self.loader = loader or _default_loader
        self.retry_s = retry_s
        self.current = None        # (detector, info) or None; replaced as one tuple => atomic for readers
        self.version = 0           # bumped on every swap (tests / diagnostics)
        self.error = None
        self._sig = None           # (mtime_ns, size) of the last handled active.json
        self._failed_at = 0.0
        self._lock = threading.Lock()

    def get(self):
        return self.current

    def info(self):
        c = self.current
        return dict(c[1]) if c else None

    def _set(self, cur, err=None):
        self.current = cur
        self.error = err
        self.version += 1

    def check(self, now=None):
        """Poll active.json once. Returns True when the served model changed."""
        with self._lock:
            now = time.monotonic() if now is None else now
            try:
                st = os.stat(self.active_path)
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                sig = None
            if sig == self._sig and (self.current is not None or self.error is None or now - self._failed_at < self.retry_s):
                return False
            self._sig = sig
            if sig is None:
                had = self.current is not None
                self._set(None)
                if had:
                    log.info("custom model: active.json gone, serving without custom")
                return had
            try:
                with open(self.active_path, "r", encoding="utf-8") as f:
                    act = json.load(f)
                if not isinstance(act, dict):
                    raise ValueError("active.json is not an object")
            except (OSError, ValueError) as e:
                return self._fail("active.json unreadable: %s" % e, now)
            mid = act.get("id")
            if not mid:
                had = self.current is not None
                self._set(None)
                if had:
                    log.info("custom model: deactivated (back to COCO)")
                return had
            if self.current is not None and self.current[1].get("id") == mid and self.current[1].get("updated") == act.get("updated"):
                return False
            path = act.get("path") or ""
            if not os.path.isfile(path):
                alt = os.path.join(os.path.dirname(self.active_path), str(mid), "model.onnx")
                path = alt if os.path.isfile(alt) else path
            classes = [str(c) for c in act.get("classes") or []] or None
            try:
                det = self.loader(path, None, self.threads)   # names=None: read them from the ONNX metadata
                names = list(det.names) if getattr(det, "names", None) else classes
                if not names:
                    names = classes
                if not names:
                    raise ValueError("model has no class names")
                det.names = names
            except Exception as e:  # noqa: BLE001 - a bad model must never take the detector down
                return self._fail("load failed for %s: %s" % (mid, e), now)
            info = {"id": mid, "name": act.get("name") or mid, "classes": names,
                    "imgsz": int(getattr(det, "size", 0) or act.get("imgsz") or 0), "updated": act.get("updated")}
            self._set((det, info))
            log.info("custom model loaded: %s (%d classes, imgsz %s)", mid, len(names), info["imgsz"])
            return True

    def _fail(self, msg, now):
        log.warning("custom model unavailable: %s", msg)
        had = self.current is not None
        self._failed_at = now
        self._set(None, msg)
        return had
