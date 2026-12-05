# syntax=docker/dockerfile:1
# --- base: torch(CPU) + ultralytics + API deps + weights baked at build time ---
FROM python:3.11.15-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics WEIGHTS_DIR=/weights DATA_DIR=/data
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install ultralytics==8.4.226 onnx==1.23.2 onnxslim==0.1.99 opencv-python-headless==4.10.0.84 \
    fastapi==0.115.6 "uvicorn[standard]==0.34.0" python-multipart==0.0.20 pyyaml \
    --extra-index-url https://download.pytorch.org/whl/cpu
# weights baked in: runtime needs no network
RUN mkdir /weights && cd /weights && python - <<EOF
from ultralytics.utils.downloads import attempt_download_asset
import os
for w, must in (("yolo26n-seg.pt", 1), ("yolo26s-seg.pt", 1), ("sam2.1_t.pt", 1), ("mobile_sam.pt", 0)):
    try:
        attempt_download_asset("/weights/" + w)
    except Exception as e:
        print("download failed", w, e)
        if must: raise
    print(w, os.path.getsize("/weights/" + w) if os.path.exists("/weights/" + w) else "MISSING", flush=True)
    assert os.path.exists("/weights/" + w) or not must
EOF
RUN chmod -R a+rX /weights
WORKDIR /app
COPY app/ /app/app/

# --- test stage (pytest only here; tests never import torch) ---
FROM base AS test
COPY requirements-dev.txt /tmp/
RUN pip install -r /tmp/requirements-dev.txt
COPY tests/ /app/tests/
COPY tools/ /app/tools/
RUN python -m pytest -q /app/tests

# --- final runtime ---
FROM base AS runtime
RUN useradd -r -u 10001 -m -d /nonexistent-home app 2>/dev/null; mkdir -p /data && chown 10001:10001 /data
COPY tools/ /app/tools/
USER 10001
EXPOSE 8800
HEALTHCHECK --interval=15s --timeout=4s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/api/train/health', timeout=3)"
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8800", "--log-level", "warning"]
