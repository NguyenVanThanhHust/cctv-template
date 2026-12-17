#!/usr/bin/env bash
# Run the clip recorder from source inside the DeepStream dev container.
# Usage (from anywhere):
#   ./run_dev.sh                                   # uses configs/app_config.yml
#   ./run_dev.sh -i rtsp://user:pass@ip/stream -n gate01 --clip-duration 15
#   ./run_dev.sh -i /dev/video0 -n usbcam
#   ./run_dev.sh --model dfine -i rtsp://... -n cam1 -i rtsp://... -n cam2
#   ./run_dev.sh bash                              # interactive shell in the container
set -euo pipefail

IMAGE="${IMAGE:-quaden/cctv:ds70_img}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DEVICES=()
for d in /dev/video*; do [ -e "$d" ] && DEVICES+=(--device "$d"); done

# Build the nvinfer bbox parsers (yolov7, dfine, ...) once.
for d in "$APP_DIR"/parsers/*/; do
  name="$(basename "$d")"
  if [ ! -f "$d/libnvdsinfer_custom_impl_${name}.so" ]; then
    docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$APP_DIR:/app" -w /app \
      --entrypoint bash "$IMAGE" -c "make -C parsers/${name} CUDA_VER=12.2"
  fi
done

if [ "${1:-}" = "bash" ]; then
  CMD=(bash)
else
  CMD=(python3 -m app.main "$@")
fi

TTY=(); [ -t 0 ] && TTY=(-it)
exec docker run --rm "${TTY[@]}" --gpus all --network host --shm-size 2G \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e TZ="$(cat /etc/timezone 2>/dev/null || echo UTC)" -v /etc/localtime:/etc/localtime:ro \
  --group-add video "${DEVICES[@]}" \
  -v "$APP_DIR:/app" -w /app \
  --entrypoint "${CMD[0]}" "$IMAGE" "${CMD[@]:1}"
