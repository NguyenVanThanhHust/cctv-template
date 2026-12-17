# ai_app: DeepStream CCTV clip recorder

Takes one or more **RTSP streams / USB cameras / video files**, runs **YOLOv7 or D-FINE + NvDCF tracker**
on the GPU, and continuously writes **short video clips** (default 10 s) with a
**JSON metadata file per clip** (who/what appeared, when, where, with track IDs).

```
output/
└── cam01/
    ├── clips_index.jsonl                      # one line per finished clip (easy to tail / ingest)
    └── 20261217/
        ├── cam01_20261217_112502_00000.mp4    # short clip (H.264)
        ├── cam01_20261217_112502_00000.json   # its metadata
        ├── cam01_20261217_112512_00001.mp4
        └── cam01_20261217_112512_00001.json
```

The `.json` file is written **after** the matching `.mp4` is closed, using an atomic rename.
Treat **"the .json exists" as "the clip is complete"**, e.g. a backend uploader can watch for `*.json`.

---

## 1. Pipeline

```mermaid
flowchart LR
    S0["src 0<br/>RTSP / file<br/>(nvurisrcbin)"] --> MUX
    S1["src 1<br/>USB cam<br/>(v4l2src→nvvideoconvert)"] --> MUX
    MUX["nvstreammux<br/>batch=N, 1920x1080"] --> PGIE["nvinfer<br/>YOLOv7 640x640 FP16"]
    PGIE --> TRK["nvtracker<br/>NvDCF"]
    TRK --> DEMUX["nvstreamdemux"]
    DEMUX -->|"src_i (per camera)"| Q["queue<br/>⚑ metadata probe"]
    Q --> OSD["(optional)<br/>nvdsosd"]
    OSD --> ENC["nvvideoconvert → nvv4l2h264enc<br/>→ h264parse"]
    ENC --> SPLIT["splitmuxsink<br/>max-size-time = clip length"]
    SPLIT --> FILES[("clip.mp4 + clip.json")]
```

| Stage | Element | Notes |
|---|---|---|
| Source | `nvurisrcbin` (RTSP/file), `v4l2src` (camera) | RTSP: TCP, auto-reconnect (`rtsp.reconnect_interval_sec`) |
| Batch | `nvstreammux` | every camera is scaled to `streammux.width x height`, so the clip and the bbox coordinates use this resolution |
| Detect | `nvinfer` + custom parser `parsers/<model>` | YOLOv7: NMS by nvinfer (`cluster-mode=2`). D-FINE: NMS-free (`cluster-mode=4`) |
| Track | `nvtracker` NvDCF (`config_tracker_NvDCF_perf.yml` from DS samples) | gives `track_id` |
| Split | `nvstreamdemux` | one recording branch per camera |
| Metadata | pad probe on the per-camera `queue` sink | reads `NvDsFrameMeta`/`NvDsObjectMeta` via `pyds` |
| Record | `nvv4l2h264enc` → `h264parse` → `splitmuxsink` | cut on keyframes, so the GOP is kept short (see §5) |

### How frames are matched to clips (the important part)
`splitmuxsink` decides where a clip starts, and it can only cut on a keyframe. The encoder also adds
latency, so "the probe saw a frame" does not mean "that frame goes in the current file". The matching
is therefore done with **buffer PTS**, which stays the same from the probe through the encoder into splitmuxsink:

1. The probe calls `writer.add_frame(pts, record)` → appended to a pending list.
2. When a new clip starts, `splitmuxsink` emits `format-location-full(fragment_id, first_sample)`.
   We take `P = first_sample.pts`: every pending frame with `pts < P` belongs to the previous clip.
   The callback also returns the new file name.
3. The bus message `splitmuxsink-fragment-closed(location)` says the previous `.mp4` is finalized.
4. When **both** 2 and 3 have happened for a clip, its JSON is written (`app/clip_writer.py`).
5. On EOS (file end or Ctrl+C), the remaining frames go to the last clip.

**Stopping**: Ctrl+C / SIGTERM (`docker stop`) injects EOS directly into every camera's recording
branch, not into the sources. This also works while an RTSP camera is disconnected. The last clip is
then finalized and its JSON is written. If EOS doesn't complete within 10 s, the app exits anyway.
A second Ctrl+C (> 2 s later) forces exit, and the last mp4 may then be unreadable. Use `container: mkv`
if the process may be killed hard (`kill -9`, power loss).

**Dead cameras**: if a camera ends without producing a single frame (wrong caps, unplugged, empty file),
its recording branch is removed. splitmuxsink would otherwise crash on an EOS without data. Other cameras
keep running.

---

## 2. Folder layout

```
ai_app/
├── app/
│   ├── main.py            # CLI, pipeline build, probe, bus handling
│   ├── sources.py         # RTSP/file (nvurisrcbin) and V4L2 camera source bins
│   └── clip_writer.py     # frame→clip matching, JSON + clips_index.jsonl writer
├── configs/
│   ├── app_config.yml     # sources, clip length, encoder, tracker… (all overridable from CLI)
│   ├── pgie_yolov7.txt    # nvinfer config for YOLOv7    (--model yolov7, default)
│   └── pgie_dfine.txt     # nvinfer config for D-FINE-M  (--model dfine)
├── parsers/yolov7/        # nvinfer custom bbox parser (C++) for raw YOLOv7 output
├── parsers/dfine/         # nvinfer custom bbox parser (C++) for D-FINE [B,300,6] output
├── models/yolov7/         # yolov7.onnx (+ generated .engine), labels.txt (COCO 80)
├── models/dfine/          # dfine_m_obj2coco.onnx (+ generated .engine), labels.txt (COCO 80)
├── tools/export_dfine_onnx.py  # D-FINE .pth -> single-input ONNX for DeepStream
├── output/                # clips + metadata (git-ignored)
├── Dockerfile             # deploy image
└── run_dev.sh             # run from source in the dev container
```

---

## 3. Replicate from scratch

### 3.1 Host requirements
- NVIDIA GPU with NVENC (tested: RTX 3060 Laptop, driver 580) + `nvidia-container-toolkit`
- Docker image with **DeepStream 7.0 + pyds**: `quaden/cctv:ds70_img`.
  It is built from `deepstream-samples/dockers/ds70_dev.Dockerfile`:
  ```bash
  cd /mnt/extra_disk/workspace/deepstream-samples
  docker build -t quaden/cctv:ds70_img -f dockers/ds70_dev.Dockerfile ./dockers/
  ```

### 3.2 Get the YOLOv7 ONNX
The model is the **official YOLOv7 export without NMS** (`--grid`, no `--end2end`):
input `images [B,3,640,640]`, output `output [B,25200,85]` = `cx,cy,w,h,obj,80 class scores`.

Copy it from the existing Triton practice repo:
```bash
cp /mnt/extra_disk/workspace/triton-server-practice/yolov7/tensorrt_backend/yolov7.onnx models/yolov7/
```
Or export it again:
```bash
git clone https://github.com/WongKinYiu/yolov7 && cd yolov7
wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt
python export.py --weights yolov7.pt --grid --simplify --img-size 640 640 --dynamic-batch
# -> yolov7.onnx ; do NOT pass --end2end / --include-nms (the parser expects raw output)
```
`models/yolov7/labels.txt` holds the 80 COCO names, one per line, in class-id order.

### 3.2b Get the D-FINE ONNX
nvinfer can feed only **one** input. The official D-FINE `export_onnx.py` has two (`images`, `orig_target_sizes`)
and an int64 `labels` output, so use `tools/export_dfine_onnx.py`. It wraps model + postprocessor with a
fixed size and outputs one float tensor `output [B,300,6]` = `x1,y1,x2,y2` (640×640 pixels), `score`, `label`.

Needs the D-FINE repo + torch, onnx, onnxruntime, onnxsim, faster-coco-eval. The host venv
`/mnt/extra_disk/workspace/dev_venv` has all of them; the NGC PyTorch container can't pip install them
because of the SSL-inspecting proxy.
```bash
cd ai_app
/mnt/extra_disk/workspace/dev_venv/bin/python tools/export_dfine_onnx.py \
  --repo /mnt/extra_disk/workspace/D-FINE-D-Fire \
  -c configs/dfine/objects365/dfine_hgnetv2_m_obj2coco.yml \
  -r /mnt/extra_disk/workspace/D-FINE-D-Fire/dfine_m_obj2coco.pth \
  -o models/dfine/dfine_m_obj2coco.onnx
cp models/yolov7/labels.txt models/dfine/labels.txt   # same COCO-80 order (D-FINE labels are 0..79)
```
Expected output: `[export] onnxruntime vs torch, batch 1/2: max detection mismatch ~1e-4`.
- Other sizes: `dfine_{n,s,m,l,x}` with the matching yml (`configs/dfine/dfine_hgnetv2_<s>_coco.yml` for
  `*_coco.pth`, `configs/dfine/objects365/dfine_hgnetv2_<s>_obj2coco.yml` for `*_obj2coco.pth`). Then change
  `onnx-file`/`model-engine-file` in `configs/pgie_dfine.txt`.
- Your own fine-tuned D-FINE (e.g. fire/smoke): export it the same way with its yml/pth, write its
  `labels.txt`, and set `num-detected-classes`.
- Pitfall (already handled): the export traces with **batch 2**. D-FINE's decoder has a Python branch on batch
  size, and a graph traced at batch 1 fails for batch ≥ 2 (= 2+ cameras).

### 3.3 Build the parsers
```bash
for m in yolov7 dfine; do
  docker run --rm --gpus all -v $PWD:/app -w /app --entrypoint bash quaden/cctv:ds70_img \
    -c "make -C parsers/$m CUDA_VER=12.2"
done
# -> parsers/<m>/libnvdsinfer_custom_impl_<m>.so
```
(`run_dev.sh` builds every missing parser automatically.)

### 3.4 Run (from source, dev)
```bash
cd ai_app
./run_dev.sh                                             # sources from configs/app_config.yml (sample video)
./run_dev.sh -i rtsp://user:pass@192.168.1.10:554/stream1 -n gate01
./run_dev.sh -i rtsp://.../cam1 -n cam1 -i rtsp://.../cam2 -n cam2 --clip-duration 15
./run_dev.sh -i /dev/video0 -n usbcam --gop 5            # USB camera (see camera: in config)
./run_dev.sh -i /path/in/container/video.mp4 --draw-osd   # bboxes burned into clips
./run_dev.sh --model dfine -i rtsp://.../cam1 -n cam1 -i rtsp://.../cam2 -n cam2   # D-FINE instead of YOLOv7
./run_dev.sh bash                                        # shell inside the container
```
On the **first run, nvinfer builds the TensorRT engine** (about 5–10 min for YOLOv7 FP16). It is saved as
`models/yolov7/yolov7.onnx_b<N>_gpu0_fp16.engine` and reused afterwards. `N` = the number of sources,
so changing the number of cameras triggers one rebuild. An engine is tied to the GPU and TensorRT version,
so never copy it between machines.

CLI options (override `app_config.yml`):

| Option | Meaning |
|---|---|
| `-c FILE` | config file (default `configs/app_config.yml`) |
| `-i SRC` (repeat) | source: `rtsp://…`, file path / `file://…`, `/dev/videoN`; replaces config sources |
| `-n NAME` (repeat) | camera name for each `-i`, in the same order (default `cam01`, `cam02`…) |
| `-o DIR` | output folder (default `ai_app/output`) |
| `--clip-duration S` | seconds per clip |
| `--container mp4\|mkv` | file format |
| `--metadata-level full\|summary` | `summary` drops the per-frame list |
| `--draw-osd` | draw boxes/labels in the saved video |
| `--model yolov7\|dfine` | detector, shortcut for `--pgie-config configs/pgie_<model>.txt` |
| `--pgie-config FILE` | another nvinfer config (another model) |
| `--gop N` | encoder keyframe interval in frames (0 = auto) |

### 3.5 Run (deploy image)
```bash
cd ai_app
docker build -t cctv-ai-app .
docker run --rm --gpus all --network host \
  -v $PWD/models:/app/models -v $PWD/output:/app/output \
  cctv-ai-app -i rtsp://user:pass@ip/stream -n gate01
```

---

## 4. Metadata format (`<clip>.json`, schema_version 1)

```jsonc
{
  "schema_version": 1,
  "clip_id": "cam01_20261217_112502_00000",
  "camera": { "name": "cam01", "source_id": 0, "uri": "rtsp://***@192.168.1.10/stream1" }, // password masked
  "video": { "file": "cam01_20261217_112502_00000.mp4", "path": "/app/output/cam01/20261217/...",
             "container": "mp4", "codec": "h264", "width": 1920, "height": 1080, "size_bytes": 5012345 },
  "start_time": "2026-12-17T11:25:02.120+07:00",   // wall clock of first frame (nvstreammux sys ts)
  "end_time":   "2026-12-17T11:25:12.087+07:00",
  "duration_sec": 10.0,
  "num_frames": 300,
  "summary": {
    "unique_objects_by_class": { "person": 3, "car": 5 },   // distinct track ids per class
    "max_objects_in_frame": 6,
    "has_objects": true,
    "tracks": [
      { "track_id": 12, "class_id": 0, "label": "person",
        "first_seen_sec": 0.0, "last_seen_sec": 7.43, "num_frames": 223,
        "max_confidence": 0.91,
        "first_bbox": [100.0, 200.0, 50.0, 120.0], "last_bbox": [400.0, 210.0, 52.0, 118.0] }
    ]
  },
  "frames": [                         // only with metadata_level: full
    { "index": 0, "frame_num": 1234, "offset_sec": 0.0, "timestamp": "2026-12-17T11:25:02.120+07:00",
      "objects": [
        { "track_id": 12, "class_id": 0, "label": "person",
          "confidence": 0.88, "tracker_confidence": 0.95,
          "bbox": [100.0, 200.0, 50.0, 120.0] }      // left, top, width, height in clip pixels
      ] }
  ]
}
```
- `offset_sec` = time from the start of the clip, so it can be used to seek in the video.
- `bbox` is in the **clip's pixel space** (`streammux.width x height`).
- `confidence` can be `-1.0` (or `0`) on frames where the tracker kept the object but the detector did
  not fire on that frame.

`clips_index.jsonl` (one line per clip):
```json
{"clip_id": "...", "start_time": "...", "end_time": "...", "duration_sec": 10.0, "num_frames": 300,
 "video": ".../x.mp4", "metadata": ".../x.json", "unique_objects_by_class": {"person": 3}}
```

---

## 5. Configuration notes (`configs/app_config.yml`)
- **Clip length vs keyframes (GOP)**: splitmuxsink can only cut on a keyframe and closes a clip on the
  last keyframe **before** `clip_duration_sec`. On dGPU, `nvv4l2h264enc` reads `iframeinterval` only at
  start-up and ignores splitmuxsink's keyframe requests, so the GOP must be set up front:
  - `encoder.iframe_interval: 0` (auto) = `camera.fps` for V4L2 if set, else **15 frames**
    (0.5–0.6 s at 25/30 fps CCTV).
  - Rule of thumb: GOP ≤ fps/2, and ideally `clip_duration × fps` divisible by GOP → exact clip length.
  - Tested: 30 fps file, GOP 15, 10 s → 10.0 s clips. A 10 fps webcam with GOP 30 (3 s) gave 3 s clips;
    with `--gop 5` it gave 5.0 s clips.
- **Timestamps**: `start_time`/`timestamp` are the system time when the frame entered nvstreammux. For
  live sources that is effectively the capture time. For **files** it is processing time (a file runs
  faster than real time), so use `offset_sec` instead. `run_dev.sh` passes the host timezone into the
  container; otherwise times are UTC.
- **JSON size**: `metadata_level: full` is about 1 MB per 10 s clip on a busy street (≈40 objects/frame).
  Use `summary` if per-frame boxes are not needed.
- **RTSP**: `rtsp.latency_ms` is the jitter buffer size. With `reconnect_interval_sec > 0`, nvurisrcbin
  reconnects when no data arrives for that long. Errors from RTSP sources are logged and do not stop the app.
- **USB camera**: set `camera.format` (`raw` = YUYV, `mjpeg`), `width/height/fps` to a mode the camera
  supports (`v4l2-ctl --list-formats-ext -d /dev/video0`). `fps: 0` lets the camera choose; forcing an
  fps the camera can't do gives `not-negotiated` (e.g. the laptop webcam only does YUYV 1280x720 at **10 fps**,
  30 fps needs `format: mjpeg`). Docker needs `--device /dev/video0 --group-add video` (done by `run_dev.sh`).
- **Detection threshold / NMS**: `configs/pgie_yolov7.txt` → `[class-attrs-all] pre-cluster-threshold`
  (score = obj × class) and `nms-iou-threshold`. Per-class: add `[class-attrs-<id>]`.
- **Fewer classes in metadata**: the simplest way is to filter by `label` downstream. To drop classes
  inside DeepStream, add `[class-attrs-<id>] pre-cluster-threshold=1.1` for the classes you don't want.

### Models

| | YOLOv7 (`--model yolov7`, default) | D-FINE-M (`--model dfine`) |
|---|---|---|
| Weights | official `yolov7.pt` (COCO) | `dfine_m_obj2coco.pth` (Objects365 → COCO) |
| Input | 640×640 letterbox (`maintain-aspect-ratio=1`, symmetric padding) | 640×640 plain resize (`maintain-aspect-ratio=0`) |
| Output | `[B,25200,85]` raw | `[B,300,6]` decoded, top-300 |
| NMS | nvinfer `cluster-mode=2`, IoU 0.45 | none (`cluster-mode=4`) |
| Threshold | `pre-cluster-threshold=0.35` (obj × cls) | `pre-cluster-threshold=0.5` (sigmoid score) |
| Classes | COCO-80 | COCO-80 (same `labels.txt`) |

Both models emit the same metadata format, so consumers don't need to know which model ran.

### Adding another model
1. Export to ONNX with a single fixed-size image input.
2. Write a parser in `parsers/<model>/` that returns `NvDsInferParseObjectInfo` in network-input pixels
   (see `parsers/yolov7/nvdsparsebbox_yolov7.cpp`).
3. Copy `pgie_yolov7.txt` → `pgie_<model>.txt`, change `onnx-file`, `infer-dims`, `output-blob-names`,
   `parse-bbox-func-name`, `custom-lib-path`, `num-detected-classes`, and preprocessing (`net-scale-factor`, `offsets`).
4. Run with `--model <model>` (or `--pgie-config configs/pgie_<model>.txt`). The app code does not change.

---

## 6. Troubleshooting
| Symptom | Fix |
|---|---|
| `deserialize engine ... failed, try rebuild` | Normal on the first run or when N sources changes; the engine is built and cached |
| no `.so` / `parse-bbox-func-name` not found | build the parser (3.3) |
| `does not have property insert-sps-pps` | dGPU vs Jetson encoder differences; the code checks with `find_property` |
| clips shorter than `clip_duration` | GOP too long for the camera fps: lower `--gop` (§5) |
| `Device '/dev/video0' is busy` | another process/container holds the camera |
| `pipeline failed to start` | a file source doesn't exist (paths are inside the container!), or the parser `.so` is not built |
| `decoder did not pick an NVIDIA decoder` | the stream codec is not supported by NVDEC (e.g. MJPEG over RTSP) |
| last clip unreadable after kill | use Ctrl+C once (EOS), or `container: mkv` |
| USB camera `not-negotiated` | wrong `camera.format/width/height/fps` for that camera |

## 7. What was tested (2026-12-17, RTX 3060 Laptop, DS 7.0 container `quaden/cctv:ds70_img`)
| Input | Result |
|---|---|
| file `sample_1080p_h264.mp4`, 10 s clips | 5 clips (4×10.0 s + 8.1 s), frames in mp4 == frames in JSON for every clip |
| RTSP (mediamtx + ffmpeg loop), 5 s clips, Ctrl+C | clips + JSON consistent, clean exit 0, last clip finalized |
| RTSP publisher stopped | nvurisrcbin reconnects every 10 s, app keeps running, Ctrl+C still finalizes |
| `--draw-osd --container mkv` | boxes/labels/track IDs drawn correctly (YOLOv7 letterbox mapping OK) |
| webcam `/dev/video0` (YUYV 720p @10 fps), `--gop 5` | 5.0 s clips |
| missing file | clear error, exit 1 |
| **D-FINE-M**, 2 RTSP streams (street + walk, 1080p30), `--draw-osd`, about 80 s, Ctrl+C | 17 clips (8 + 9), all frames match, schema valid, no shared track IDs, boxes visually correct, clean exit 0. FP16 engine build about 7 min. |
| 2 streams at once (1080p + 720p files), 10 s clips | 10 clips, each camera in its own folder; frames match; no track ID shared between cameras; 720p upscaled to 1920x1080 |

YOLOv7 FP16 engine build: about 7 min on the first run.

Test RTSP server locally:
```bash
docker run -d --name rtsp_test -p 8554:8554 bluenviron/mediamtx:latest
ffmpeg -re -stream_loop -1 -i sample.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/cam1
./run_dev.sh -i rtsp://127.0.0.1:8554/cam1 -n gate01 --clip-duration 5
```

## 8. References
- `deepstream-samples/apps/standard_pipeline` (base pipeline style)
- `working/deepstream/ds_sample_apps/deepstream-testsr` (smart record, alternative event-based recording)
- `deepstream_python_apps`: `deepstream-test3` (nvurisrcbin), `deepstream-demux-multi-in-multi-out` (demux per stream)
