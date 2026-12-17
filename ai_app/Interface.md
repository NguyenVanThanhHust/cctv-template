# ai_app: Interface specification (inputs / outputs)

| | |
|---|---|
| Module | `ai_app` (DeepStream CCTV clip recorder) |
| Interface version | **1** (= `schema_version` in clip metadata) |
| Machine-readable schemas | [`schemas/clip_metadata.schema.json`](schemas/clip_metadata.schema.json), [`schemas/clip_index_line.schema.json`](schemas/clip_index_line.schema.json) (JSON Schema 2020-12) |
| How to build/run | [`Readme.md`](Readme.md) |

```
                 ┌──────────────────────────────── ai_app ───────────────────────────────┐
 RTSP / file /   │                                                                       │   <out>/<cam>/<YYYYmmdd>/<clip_id>.mp4
 USB camera  ───▶│  decode → YOLOv7 → tracker → per-camera H.264 encode → split clips    │──▶<out>/<cam>/<YYYYmmdd>/<clip_id>.json
                 │                                                                       │   <out>/<cam>/clips_index.jsonl
 config + CLI ──▶│                                                                       │──▶ stdout/stderr log, exit code
 model files  ──▶│                                                                       │
                 └───────────────────────────────────────────────────────────────────────┘
```

The module has **no network API**. It only *pulls* video and *writes files*. Downstream services (backend,
uploader, UI) consume the output folder; see §3.4 for the contract they can rely on.

---

## 1. Inputs

### 1.1 Video sources
One process handles **1..N sources**. Each source has a **name** (camera ID) and a **URI**.

| Kind | Accepted forms | Requirements | Behaviour |
|---|---|---|---|
| RTSP camera | `rtsp://[user:pass@]host[:port]/path`, `rtsps://…` | H.264 or H.265 video track (NVDEC-decodable) | TCP transport, jitter buffer `rtsp.latency_ms`, reconnects when no data for `rtsp.reconnect_interval_sec` (forever by default). Audio is ignored. |
| Video file | `file:///abs/path.mp4` or plain path (`/abs/path.mp4`, `rel/path.mp4`) | container/codec GStreamer can demux; H.264/H.265 for GPU decode | Processed faster than real time. The source ends at end of file. |
| HTTP(S) stream | `http://…`, `https://…` | as above | Treated as live. |
| V4L2 / USB camera | `/dev/videoN` (or `v4l2:///dev/videoN`) | mode set by `camera.format/width/height/fps` must be supported by the device | `raw` (YUYV) or `mjpeg`. With `fps: 0` the camera chooses. Container needs `--device /dev/videoN --group-add video`. |

Rules:
- **Camera name** (`name` / `-n`): it is used as a folder name and as a filename prefix. Use `[A-Za-z0-9_-]` only and keep it
  **unique per process**. Default: `cam01`, `cam02`, … in input order.
- `source_id` = 0-based position of the source in the list. It is only stable while the list order is unchanged.
- Paths are **as seen inside the container** (`/app/...`), not host paths.
- Every source is scaled to `streammux.width × streammux.height` (default 1920×1080) before processing.
  The output clips and all bbox coordinates use that resolution, whatever the camera's native resolution is.

### 1.2 Configuration (`configs/app_config.yml`)
Default file: `configs/app_config.yml`; choose another with `-c`. Relative paths are relative to `ai_app/`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `sources[]` | list of `{name, uri}` | sample file | input sources (§1.1) |
| `output.dir` | path | `./output` | output root `<out>` |
| `output.clip_duration_sec` | number > 0 | `10` | target clip length (see §3.5 for the real length) |
| `output.container` | `mp4` \| `mkv` | `mp4` | clip container |
| `output.metadata_level` | `full` \| `summary` | `full` | `full` adds the per-frame `frames[]` array |
| `output.draw_osd` | bool | `false` | burn boxes/labels/track IDs into the clip pixels |
| `encoder.bitrate` | int (bit/s) | `4000000` | H.264 bitrate per camera |
| `encoder.iframe_interval` | int (frames) | `0` = auto | GOP; auto = `camera.fps` for V4L2 if set, else 15 |
| `streammux.width/height` | int | `1920/1080` | processing and output resolution |
| `streammux.batched_push_timeout_us` | int | `40000` | max wait to form a batch |
| `rtsp.latency_ms` | int | `200` | RTSP jitter buffer |
| `rtsp.reconnect_interval_sec` | int | `10` | 0 = no auto-reconnect |
| `rtsp.reconnect_attempts` | int | `-1` | -1 = forever |
| `camera.format` | `raw` \| `mjpeg` | `raw` | V4L2 pixel format |
| `camera.width/height` | int | `1280/720` | V4L2 capture size |
| `camera.fps` | int | `0` | 0 = device default |
| `inference.pgie_config` | path | `configs/pgie_yolov7.txt` | nvinfer config (model) |
| `inference.tracker_config` / `tracker_lib` | path | NvDCF perf (DS sample) | tracker |
| `inference.tracker_width/height` | int | `960/544` | tracker working resolution |
| `gpu_id` | int | `0` | GPU used by every element |

### 1.3 Command line (overrides the config)
```
python3 -m app.main [-c CONFIG] [-i SRC]... [-n NAME]... [-o DIR] [--clip-duration S]
                    [--container mp4|mkv] [--metadata-level full|summary] [--draw-osd]
                    [--model yolov7|dfine] [--pgie-config FILE] [--gop N]
```
- Any `-i` **replaces** `sources` from the config. The `-n` values are matched to the `-i` values by order.
- `run_dev.sh` passes all arguments through.

### 1.4 Model files (must exist before start)
Selected with `--model yolov7` (default) or `--model dfine`.

**YOLOv7**

| File | Purpose |
|---|---|
| `models/yolov7/yolov7.onnx` | YOLOv7 ONNX, input `images [B,3,640,640]`, output `output [B,25200,85]`, no NMS |
| `models/yolov7/labels.txt` | 80 COCO class names, one per line, line *k* = `class_id` *k* |
| `parsers/yolov7/libnvdsinfer_custom_impl_yolov7.so` | bbox parser, built in the container |
| `models/yolov7/yolov7.onnx_b<N>_gpu0_fp16.engine` | *generated* on first run (about 7 min), N = number of sources; GPU/TensorRT specific |

**D-FINE**

| File | Purpose |
|---|---|
| `models/dfine/dfine_m_obj2coco.onnx` | made by `tools/export_dfine_onnx.py`: input `images [B,3,640,640]`, output `output [B,300,6]` = x1,y1,x2,y2,score,label |
| `models/dfine/labels.txt` | 80 COCO names (same as YOLOv7) |
| `parsers/dfine/libnvdsinfer_custom_impl_dfine.so` | bbox parser |
| `models/dfine/dfine_m_obj2coco.onnx_b<N>_gpu0_fp16.engine` | *generated* on first run |

The class set (`class_id` → `label`) is defined **by the model**, not by this interface. With the default
model it is COCO-80 (`0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck, …`). Consumers should key on
`label`, or load `labels.txt`.

### 1.5 Runtime environment
| Item | Value |
|---|---|
| Image | `quaden/cctv:ds70_img` (DeepStream 7.0, pyds) or the `Dockerfile` image |
| GPU | NVIDIA with NVDEC/NVENC, `--gpus all` |
| Env | `TZ` (timestamps are in this timezone; UTC if unset), optional `GST_DEBUG` |
| Mounts | `models/` (read, plus engine write on first run), `<out>` (write) |
| Network | reachability of the RTSP cameras (`--network host` in `run_dev.sh`) |
| Signals | `SIGINT` / `SIGTERM` = graceful stop (§4) |

---

## 2. Processing (for reference only)
```
source → GPU decode → nvstreammux (W×H, batch N) → YOLOv7 (nvinfer, FP16) → NvDCF tracker → per camera:
         → [nvdsosd] → NVENC H.264 → splitmuxsink (clip_duration) + metadata probe → files
```
Detection thresholds and NMS settings are in `configs/pgie_yolov7.txt` (`pre-cluster-threshold=0.35`, `nms-iou-threshold=0.45`).

---

## 3. Outputs

### 3.1 Folder layout
```
<out>/
└── <camera_name>/
    ├── clips_index.jsonl                         # append-only, one line per finished clip (§3.4)
    └── <YYYYmmdd>/                               # local date when the clip started
        ├── <clip_id>.mp4  (or .mkv)              # the video clip (§3.2)
        ├── <clip_id>.json                        # its metadata (§3.3)
        └── <clip_id>.json.tmp                    # transient only; never read it
```
`clip_id` = `<camera_name>_<YYYYmmdd>_<HHMMSS>_<seq:05d>`
- `YYYYmmdd_HHMMSS` = local wall-clock time when the clip file was opened.
- `seq` = clip counter for that camera, **restarting at 00000 each time the process starts**. Uniqueness
  comes from the time + seq pair. Clips are ≥ 1 s apart, so a `clip_id` is unique per camera.
- Example: `gate01_20261217_121841_00000.mp4` + `gate01_20261217_121841_00000.json`

### 3.2 Video clip
| Property | Value |
|---|---|
| Codec | H.264 (NVENC), progressive, SPS/PPS repeated before every keyframe |
| Container | MP4 (`mp4mux`) or Matroska (`.mkv`) |
| Resolution | `streammux.width × height` (default 1920×1080) |
| Frame rate | source frame rate (variable for live sources with jitter) |
| Audio | none |
| Starts with | a keyframe, so each clip can be decoded on its own |
| Content | the frames the detector saw; boxes are drawn on them only if `draw_osd: true` |
| Continuity | consecutive clips of one camera are back-to-back with no gap or overlap (cut on a keyframe) |

### 3.3 Clip metadata `<clip_id>.json` (schema_version 1)
Validated by `schemas/clip_metadata.schema.json`. UTF-8, pretty-printed (indent 1).

**Top level**

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | always `1` for this interface |
| `clip_id` | string | same as the file basename |
| `camera.name` | string | camera name (§1.1) |
| `camera.source_id` | int | index in the source list |
| `camera.uri` | string | source URI with credentials masked: `rtsp://***@host/...` |
| `video.file` | string | clip file name (basename) |
| `video.path` | string | absolute clip path **as seen by ai_app** (container path, e.g. `/app/output/...`) |
| `video.container` | `mp4`\|`mkv` | |
| `video.codec` | `h264` | |
| `video.width`, `video.height` | int | clip resolution = bbox coordinate space |
| `video.size_bytes` | int \| null | clip file size when the JSON was written |
| `start_time` | ISO-8601 with offset, ms | wall clock of the **first frame** of the clip (§3.5) |
| `end_time` | ISO-8601 | wall clock of the **last frame** |
| `duration_sec` | number | clip duration from frame timestamps (last − first + 1 frame period) |
| `num_frames` | int | frames in the clip = frames in the video file |
| `summary` | object | see below |
| `frames` | array | **only if `metadata_level = full`**, one entry per video frame, in order |

**`summary`**

| Field | Type | Description |
|---|---|---|
| `unique_objects_by_class` | `{label: int}` | number of distinct `track_id`s per label in this clip. Classes with no object are omitted. |
| `max_objects_in_frame` | int | largest object count in any single frame |
| `has_objects` | bool | `false` = nothing detected in the whole clip |
| `tracks[]` | array | one entry per distinct track in this clip |

**`summary.tracks[]`**

| Field | Type | Description |
|---|---|---|
| `track_id` | int \| null | tracker ID; `null` = untracked object (not expected with the tracker enabled) |
| `class_id`, `label` | int, string | class of the **first** detection of this track in the clip |
| `first_seen_sec`, `last_seen_sec` | number | offset from clip start (seek position in the video) |
| `num_frames` | int | frames in which the track appears in this clip |
| `max_confidence` | number | highest detector confidence in this clip |
| `first_bbox`, `last_bbox` | bbox | box at first/last appearance |

**`frames[]`**

| Field | Type | Description |
|---|---|---|
| `index` | int | 0-based frame index within the clip (= video frame index) |
| `frame_num` | int | frame counter of the source since the process started |
| `offset_sec` | number | PTS offset from the first frame of the clip. **Use this to seek in the video.** |
| `timestamp` | ISO-8601 | wall clock of the frame (§3.5) |
| `objects[]` | array | detections on that frame (may be empty) |

**`frames[].objects[]`**

| Field | Type | Description |
|---|---|---|
| `track_id` | int \| null | tracker ID |
| `class_id` | int | model class index (§1.4) |
| `label` | string | class name from `labels.txt` |
| `confidence` | number | detector score ≥ the model's `pre-cluster-threshold` (YOLOv7: objectness × class prob, ≥ 0.35; D-FINE: sigmoid class score, ≥ 0.5). Scores are not comparable between models. May be ≤ 0 if the tracker reports an object the detector missed on that frame. |
| `tracker_confidence` | number | NvDCF tracking confidence. Usually 0..1 but **can slightly exceed 1**. |
| `bbox` | `[left, top, width, height]` | float pixels, origin top-left, in `video.width × video.height` |

**bbox convention** (all bbox fields): `[left, top, width, height]`, pixels in the clip frame. To convert to
normalized `x1,y1,x2,y2`: `x1=left/W, y1=top/H, x2=(left+width)/W, y2=(top+height)/H`.

Example (truncated, real output):
```json
{
 "schema_version": 1,
 "clip_id": "cam01_20261217_123135_00000",
 "camera": {"name": "cam01", "source_id": 0, "uri": "file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4"},
 "video": {"file": "cam01_20261217_123135_00000.mp4", "path": "/app/output/cam01/20261217/cam01_20261217_123135_00000.mp4",
           "container": "mp4", "codec": "h264", "width": 1920, "height": 1080, "size_bytes": 5072951},
 "start_time": "2026-12-17T12:31:34.530+07:00",
 "end_time": "2026-12-17T12:31:36.858+07:00",
 "duration_sec": 10.0,
 "num_frames": 300,
 "summary": {
  "unique_objects_by_class": {"person": 14, "car": 50, "bus": 1, "backpack": 3, "bench": 2, "truck": 7, "train": 1, "bicycle": 1},
  "max_objects_in_frame": 21,
  "has_objects": true,
  "tracks": [{"track_id": 9, "class_id": 0, "label": "person", "first_seen_sec": 0.067, "last_seen_sec": 7.0,
              "num_frames": 209, "max_confidence": 0.9487,
              "first_bbox": [2.9, 387.6, 195.5, 631.3], "last_bbox": [368.3, 475.3, 48.5, 100.9]}]
 },
 "frames": [{"index": 0, "frame_num": 0, "offset_sec": 0.0, "timestamp": "2026-12-17T12:31:34.530+07:00", "objects": []},
            {"index": 50, "frame_num": 50, "offset_sec": 1.667, "timestamp": "...",
             "objects": [{"track_id": 10, "class_id": 0, "label": "person", "confidence": 0.9243,
                          "tracker_confidence": 0.9708, "bbox": [382.7, 455.1, 112.8, 283.3]}]}]
}
```
(This example comes from a file source, so it ran faster than real time: `end_time - start_time` is shorter than `duration_sec`. See §3.5.)

### 3.4 Clip index `<out>/<camera>/clips_index.jsonl`
One JSON object per line, appended when a clip is complete (validated by `schemas/clip_index_line.schema.json`):
```json
{"clip_id": "cam01_20261217_123135_00000", "start_time": "2026-12-17T12:31:34.530+07:00", "end_time": "2026-12-17T12:31:36.858+07:00",
 "duration_sec": 10.0, "num_frames": 300, "video": "/app/output/cam01/20261217/cam01_20261217_123135_00000.mp4",
 "metadata": "/app/output/cam01/20261217/cam01_20261217_123135_00000.json",
 "unique_objects_by_class": {"person": 14, "car": 50}}
```
- Lines are in completion order. The file is never rewritten or truncated by the module, so it grows across restarts.
- `video` / `metadata` are container paths. Map `/app/output` → your host mount to use them outside.

### 3.5 Contract and guarantees for consumers
1. **Completion signal**: `<clip_id>.json` appears (atomic rename from `.json.tmp`) **only after**
   `<clip_id>.mp4` is closed and finalized. Never open a clip that has no `.json` yet, because the clip is still being written.
   An index line is appended right after the JSON.
2. **Frame alignment**: `frames[i]` describes video frame `i` of the clip; `num_frames` equals the
   video's frame count (verified with ffprobe on file, RTSP and webcam inputs).
3. **Clip length**: clips are cut on keyframes, at the last keyframe **before** `clip_duration_sec`, so
   `duration_sec ∈ (clip_duration − GOP, clip_duration]`. The **first** clip of a run and the **last** clip
   (at stop/end of file) can be shorter.
4. **Time fields**:
   - `offset_sec`, `first/last_seen_sec`, `duration_sec` come from video PTS. They are exact and match the video.
   - `start_time`, `end_time`, `timestamp` are the system wall clock when each frame entered the pipeline.
     For live sources (RTSP/USB) this is capture time plus a small delay (network and jitter buffer, about 0.2–0.5 s).
     For **file** sources it is *processing* time and not meaningful as event time.
   - Timezone = container `TZ` (`run_dev.sh` passes the host timezone). The offset is always included.
5. **Track IDs** are unique per process run, across cameras (verified with 2 streams), and continue across that camera's clips, so the
   same object keeps its `track_id` in the next clip. IDs **restart after a process restart**.
6. **No gaps by design**: while a camera delivers frames, every frame lands in exactly one clip. Frames
   before the first keyframe of a run (< 1 GOP) are not recorded.
7. **On RTSP outage**: no clips are produced while the camera is down. When it comes back, recording
   continues in new clips. A clip spanning the outage may contain a time jump: its `start_time`/`end_time`
   cover the outage, while `duration_sec` counts only the recorded frames.
8. **Retention**: the module never deletes output. Cleanup and upload are the consumer's job.
9. **Disk usage** (approx.): video about `bitrate/8` bytes/s per camera (4 Mbit/s → about 1.8 GB/hour). JSON
   with `full` is about 0.3–1 MB per 10 s clip depending on object count; with `summary` it is a few KB.

### 3.6 Process outputs
**Stdout** (line-oriented, prefix-tagged, safe to parse):
```
[app] 1 source(s) -> /app/output
   - gate01: rtsp://***@192.168.1.10/stream1      (credentials masked)
[clip] gate01: gate01_20261217_121841_00000.mp4 5.0s 150 frames objects={'person': 7, 'car': 25}
[app] stopping: finalizing current clips (Ctrl+C again to force)
[app] <camera>: ended without any frame, removing its recorder
[app] end of stream
[app] done, 4 clip(s) written
```
**Stderr**: `[warn] <element>: <message>` and `[error] <element>: <message>` plus GStreamer/DeepStream logs.

**Exit codes**

| Code | Meaning |
|---|---|
| `0` | normal end: all sources finished (files), graceful stop by signal, or every recorder removed |
| `1` | failed to start (bad config, missing source file, model/parser missing) or Python exception |
| `137`/`143` | killed by Docker (`SIGKILL`/timeout); the last clip may be unreadable and its JSON missing |

---

## 4. Lifecycle
| Event | Behaviour |
|---|---|
| Start | builds/loads the TensorRT engine (first run about 7 min), then starts recording |
| File source ends | its last clip is finalized. The process exits when all sources have ended. |
| RTSP drop | warning logged, auto-reconnect, the process keeps running |
| Non-RTSP source error | graceful stop of the whole process (exit 0) |
| Source never produces a frame | its recorder is removed, the other cameras continue |
| `SIGINT`/`SIGTERM` (`docker stop`) | EOS is pushed into every recorder, the last clips and JSON are finalized, exit 0 (10 s timeout) |
| 2nd `SIGINT` (> 2 s later) | immediate exit; the last clip may be lost |

---

## 5. Versioning
- Adding new **optional** fields to the JSON does not change `schema_version`. Consumers must ignore unknown fields.
- Renaming or removing fields, or changing units or the bbox format, bumps `schema_version` (and this document).
- Changing the model changes the class set (`class_id`/`label`) but **not** the interface version.
