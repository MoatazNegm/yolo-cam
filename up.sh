#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pick_port() {
  local p py
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then
      "$py" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])' && return 0
    fi
  done
  # no python: probe random ports with bash /dev/tcp
  for _ in $(seq 1 50); do
    p=$((20000 + RANDOM % 40000))
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "$p"; return 0; fi
  done
  return 1
}
port=$(pick_port) || { echo "could not find a free port" >&2; exit 1; }
echo "PORT=$port" > .env
docker compose up -d --build
for i in $(seq 1 90); do
  d=$(docker inspect -f '{{.State.Health.Status}}' yolo-cam-detector 2>/dev/null || true)
  g=$(docker inspect -f '{{.State.Health.Status}}' yolo-cam-gateway 2>/dev/null || true)
  if [ "$d" = healthy ] && [ "$g" = healthy ]; then echo "Ready: http://localhost:$port"; exit 0; fi
  sleep 2
done
echo "Services not healthy (detector=$d gateway=$g)" >&2; exit 1
