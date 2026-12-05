"""Model registry under /data/models + atomic active.json."""
import shutil
import time

from .util import now_iso, read_json, write_json_atomic


class NotFound(Exception): pass
class Conflict(Exception): pass


def get_active(cfg) -> dict:
    a = read_json(cfg.active_json)
    return a if isinstance(a, dict) and "id" in a else {"id": None, "path": None, "classes": [], "updated": None}


def _meta(cfg, mid):
    return read_json(cfg.models / mid / "meta.json")


def list_models(cfg) -> list:
    out, aid = [], get_active(cfg)["id"]
    if cfg.models.exists():
        for d in cfg.models.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                m = read_json(d / "meta.json")
                if m and (d / "model.onnx").exists():
                    m["active"] = m.get("id") == aid
                    out.append(m)
    out.sort(key=lambda m: m.get("created", ""), reverse=True)
    return out


def get_model(cfg, mid) -> dict:
    m = _meta(cfg, mid) if mid and "/" not in mid and ".." not in mid else None
    if not m:
        raise NotFound(mid)
    m["active"] = get_active(cfg)["id"] == mid
    return m


def delete_model(cfg, mid) -> None:
    get_model(cfg, mid)
    if get_active(cfg)["id"] == mid:
        raise Conflict("cannot delete the active model; activate another model or COCO first")
    shutil.rmtree(cfg.models / mid)


def set_active(cfg, mid) -> dict:
    if mid is None:
        a = {"id": None, "path": None, "classes": [], "updated": now_iso()}
    else:
        m = get_model(cfg, mid)
        p = cfg.models / mid / "model.onnx"
        if not p.exists():
            raise NotFound(mid)
        a = {"id": mid, "path": str(p), "classes": m.get("classes", []), "imgsz": m.get("imgsz"),
             "name": m.get("name"), "updated": now_iso()}
    write_json_atomic(cfg.active_json, a)
    return a


def prune(cfg, keep=None) -> list:
    """Keep the newest 'keep' models (default cfg.keep_models) plus the active one."""
    keep = cfg.keep_models if keep is None else keep
    aid = get_active(cfg)["id"]
    removed = []
    for m in list_models(cfg)[keep:]:
        if m["id"] != aid:
            shutil.rmtree(cfg.models / m["id"], ignore_errors=True)
            removed.append(m["id"])
    return removed
