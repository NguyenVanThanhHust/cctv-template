# stream_relay

Takes **one RTSP camera stream** and re-serves it as **many RTSP streams** using
[MediaMTX](https://github.com/bluenviron/mediamtx). The camera is pulled **once**;
every output is fed from that single connection.

```
                         ┌──────────── stream-relay (MediaMTX + ffmpeg) ───────────┐
 camera ──RTSP (1 conn)──▶ cam01 ──┬── copy ───────────▶ cam01_view    (same as camera)
                         │         ├── copy ───────────▶ cam01_record  (same as camera)
                         │         ├── ffmpeg 720p/15 ─▶ cam01_ai
                         │         └── ffmpeg 640w/10 ─▶ cam01_sub
                         └──────────────────────────────────────────────────────────┘
                              all served at rtsp://<host>:8554/<name>
```

| Output mode | What it does | CPU |
|---|---|---|
| `copy` | MediaMTX pulls from its own input path. No re-encode. | ~0 |
| `transcode` | ffmpeg (libx264/libx265) resizes, changes fps/bitrate. | 1 encoder per output |

Outputs are **on demand** by default: a copy/transcode starts when the first
client connects and stops 10 s after the last one leaves. Set `on_demand: false`
on an output to keep it running all the time (e.g. so the AI pipeline gets a
frame instantly on connect).

## Files

| File | Purpose |
|---|---|
| `streams.yml` | **What you edit**: input URL and list of outputs |
| `.env.example` | Camera URL / credentials → copy to `.env` |
| `mediamtx.base.yml` | Global MediaMTX settings (ports, timeouts, protocols) |
| `render_config.py` | Turns `streams.yml` + base into the real `mediamtx.yml` at container start |
| `Dockerfile`, `entrypoint.sh`, `docker-compose.yml` | Container |

## Run

```bash
cp .env.example .env          # set CAM01_URL, RELAY_PUBLIC_HOST
vim streams.yml               # adjust outputs
docker compose up -d --build
docker compose logs -f        # first lines print every output URL
```

If the network intercepts TLS (`apk ... server certificate not trusted` during build):

```bash
docker compose build --build-arg APK_HTTP=1 && docker compose up -d
```

Play / check:

```bash
ffplay  -rtsp_transport tcp rtsp://<host>:8554/cam01_view
ffprobe -v error -rtsp_transport tcp -show_entries stream=codec_name,width,height,avg_frame_rate \
        -of csv=p=0 rtsp://<host>:8554/cam01_ai
curl -s http://127.0.0.1:9997/v3/paths/list | python3 -m json.tool   # status, readers, bytes
```

After changing `streams.yml`: `docker compose restart`.

## streams.yml reference

```yaml
auth:
  read_user: viewer          # optional; empty = anonymous read allowed
  read_pass: secret

streams:
  - name: cam01              # path of the raw input, also readable
    url: ${CAM01_URL}        # ${VAR} and ${VAR:-default} come from .env / environment
    transport: tcp           # how to pull the camera: tcp | udp | automatic
    on_demand: false         # false = camera always connected
    outputs:
      - name: cam01_view
        mode: copy
        on_demand: true      # default true
      - name: cam01_ai
        mode: transcode
        width: 1280          # omit width OR height to keep aspect ratio
        height: 720
        fps: 15
        bitrate: 2M
        codec: libx264       # libx264 | libx265
        preset: veryfast     # x264 preset
        gop: 30              # default 2 * fps
        audio: false         # true = keep first audio track as AAC
        on_demand: true      # default true
        extra_args: []       # extra ffmpeg output args, e.g. ["-profile:v", "baseline"]
```

More cameras: add more entries under `streams:`. Path names must be unique.

## Do I need to transcode to get more streams?

**No.** The camera is pulled once, and MediaMTX can serve that single feed to any number
of readers without re-encoding. Transcode only when a reader needs a *different* stream.

| Way to get more streams | Example | CPU cost | Use when |
|---|---|---|---|
| Many readers on the same path | 4 clients all read `rtsp://host:8554/cam01` | ~0 | Simplest; nothing to configure |
| `copy` outputs | `cam01_out1..outN`, `mode: copy` | ~0 | You want a separate name per consumer (per app, per-path monitoring/limits) |
| `transcode` outputs | `cam01_ai` at 720p / 15 fps | ~1 CPU core each (libx264) | A reader needs another resolution, fps, bitrate or codec |

- The real limit for readers and `copy` outputs is **network bandwidth**: each reader receives the full
  camera bitrate (e.g. 4 Mbps x N readers).
- **For DeepStream, transcoding rarely helps.** DeepStream decodes on the GPU and rescales every input
  anyway (`streammux` -> 1920x1080, then the model input 640x640), so downscaling on the CPU first saves little.
  The useful exception is **lowering fps** (30 -> 15 halves the GPU work per stream), and that can also be done
  inside DeepStream with no transcoding: set `interval=1` in the nvinfer config to run inference on every 2nd frame.

Example: 1 camera -> 4 streams. `copy` is the default choice; the two `transcode`
outputs are **optional** and are only there to show how to give one consumer a smaller /
lower-fps stream. Replace them with `mode: copy` if every consumer can take the original stream.

```yaml
streams:
  - name: cam01
    url: ${CAM01_URL}
    outputs:
      # no re-encode: same codec / resolution / fps as the camera, ~0 CPU
      - { name: cam01_out1, mode: copy }
      - { name: cam01_out2, mode: copy }
      # optional: re-encoded by ffmpeg, only when a reader needs a different stream
      - { name: cam01_out3, mode: transcode, width: 1280, height: 720, fps: 15, bitrate: 2M }
      - { name: cam01_out4, mode: transcode, width: 1280, height: 720, fps: 15, bitrate: 2M }
```

This is the same config as `test/streams.4out.yml`, which was tested with ai_app (see below).

## Notes

- **Camera password with special chars** must be URL-encoded in `CAM01_URL` (`@` → `%40`, `#` → `%23`).
- **Security**: only the relay itself (localhost inside the container) may publish
  or use the API. Readers are anonymous unless `auth.read_user` is set. The API
  (9997) and metrics (9998) are bound to `127.0.0.1` on the host.
- **Ports**: 8554/tcp RTSP; 8000-8001/udp only for clients that read over UDP
  (TCP is recommended; DeepStream/GStreamer: `protocols=tcp` / `select-rtp-protocol=4`).
  Change the host port with `RELAY_RTSP_PORT`; keep `rtspAddress: :8554` inside the container.
- **Transcode cost**: each transcoded output is a CPU libx264 encoder
  (~1 core for 1080p→720p@15). The image's ffmpeg has no NVENC; for many
  transcoded outputs consider GPU encoding or prefer `copy` where possible.
- Browser playback (HLS/WebRTC) is off; enable `hls`/`webrtc` in `mediamtx.base.yml` and publish their ports if needed.

## Tested

Fake 1080p25 H.264 camera → relay, `ffprobe` on each output:

```
cam01          h264,1920,1080,25/1
cam01_view     h264,1920,1080,25/1
cam01_record   h264,1920,1080,25/1
cam01_ai       h264,1280,720,15/1
cam01_sub      h264,640,360,10/1
```
Read auth: no credentials → `401 Unauthorized`; `viewer:s3cret@` → OK.

## Tested with ai_app (DeepStream): 1 camera -> 4 streams -> YOLOv7

Config: `test/streams.4out.yml` (2 copy + 2 transcoded 720p/15fps outputs). The transcode outputs are optional,
see *Do I need to transcode to get more streams?*).
Source: DeepStream `sample_1080p_h264.mp4` looped as a fake RTSP camera.

```bash
U=rtsp://127.0.0.1:8554      # relay host/port
cd ../ai_app && ./run_dev.sh --model yolov7 -o output_relay4 \
  -i $U/cam01_out1 -n out1 -i $U/cam01_out2 -n out2 \
  -i $U/cam01_out3 -n out3 -i $U/cam01_out4 -n out4
```

Result (RTX 3060 Laptop, batch 4): all 4 inputs produced 10 s clips with detections,
e.g. out1 `{'person': 13, 'car': 47, 'truck': 4, ...}` (301 frames, 30 fps),
out3 `{'person': 9, 'car': 35, ...}` (150 frames, 15 fps). GPU ~60 %, 1.4 GB.
Clean stop: `[app] done, 12 clip(s) written`, all mp4 readable.
The first run builds the batch-4 TensorRT engine (~7 min); later runs reuse it.
