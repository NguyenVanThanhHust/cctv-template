#!/bin/sh
set -eu
python3 /app/render_config.py /config/streams.yml /app/mediamtx.base.yml /tmp/mediamtx.yml
exec /mediamtx /tmp/mediamtx.yml
