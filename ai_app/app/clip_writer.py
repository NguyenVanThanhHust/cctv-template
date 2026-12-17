"""Pairs every short clip written by splitmuxsink with a JSON metadata file.

Threading model (all public methods are thread-safe):
  * add_frame()           - pad probe (streaming thread), one call per frame
  * next_location()       - splitmuxsink "format-location-full" (muxer thread),
                            called with the first buffer of the new clip
  * on_fragment_closed()  - bus "splitmuxsink-fragment-closed" (main loop)
  * finish()              - after pipeline EOS (main loop)

Frames are matched to clips by buffer PTS: the PTS is preserved from the probe
through the encoder into splitmuxsink, so when a new fragment starts with PTS
P, every pending frame with pts < P belongs to the previous clip. A clip's JSON
is written only after its video file is closed *and* its frames are known, so
the presence of `<clip>.json` means the clip and its metadata are complete.
"""
import json
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = 1


def mask_credentials(uri: str) -> str:
    return re.sub(r"(://)[^/@]+@", r"\1***@", uri)


def iso_ts(epoch_sec: float) -> str:
    return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).astimezone().isoformat(timespec="milliseconds")


@dataclass
class _Clip:
    fragment_id: int
    location: str
    first_pts: int
    opened_at: float
    frames: List[Tuple[int, dict]] = field(default_factory=list)


class ClipMetadataWriter:
    def __init__(
        self,
        source_id: int,
        camera_name: str,
        source_uri: str,
        output_dir: str,
        container: str,
        width: int,
        height: int,
        metadata_level: str = "full",
    ):
        self.source_id = source_id
        self.camera_name = camera_name
        self.source_uri = mask_credentials(source_uri)
        self.camera_dir = os.path.join(os.path.abspath(output_dir), camera_name)
        self.container = container
        self.width = width
        self.height = height
        self.metadata_level = metadata_level
        self.index_path = os.path.join(self.camera_dir, "clips_index.jsonl")

        self._lock = threading.Lock()
        self._pending: List[Tuple[int, dict]] = []
        self._current: Optional[_Clip] = None
        self._ready: Dict[str, _Clip] = {}   # cut done, waiting for file close
        self._closed: set = set()            # file closed, waiting for cut
        self.clips_written = 0
        self.frames_seen = 0
        os.makedirs(self.camera_dir, exist_ok=True)

    # ------------------------------------------------------------ callbacks
    def add_frame(self, pts: int, record: dict) -> None:
        with self._lock:
            self._pending.append((pts, record))
            self.frames_seen += 1

    def next_location(self, fragment_id: int, first_pts: int, now: float) -> str:
        day_dir = os.path.join(self.camera_dir, datetime.fromtimestamp(now).strftime("%Y%m%d"))
        os.makedirs(day_dir, exist_ok=True)
        stamp = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
        location = os.path.join(day_dir, f"{self.camera_name}_{stamp}_{fragment_id:05d}.{self.container}")

        to_write = None
        with self._lock:
            before = [f for f in self._pending if f[0] < first_pts]
            self._pending = [f for f in self._pending if f[0] >= first_pts]
            if self._current is not None:
                self._current.frames.extend(before)
                to_write = self._mark_ready(self._current)
            # else: frames before the very first keyframe are not in any clip -> dropped
            self._current = _Clip(fragment_id, location, first_pts, now)
        if to_write:
            self._write(to_write)
        return location

    def on_fragment_closed(self, location: str) -> None:
        to_write = None
        with self._lock:
            clip = self._ready.pop(location, None)
            if clip is not None:
                to_write = clip
            else:
                self._closed.add(location)
        if to_write:
            self._write(to_write)

    def finish(self) -> None:
        """Pipeline reached EOS: everything still pending belongs to the last clip."""
        with self._lock:
            clip, self._current = self._current, None
            if clip is not None:
                clip.frames.extend(self._pending)
            self._pending = []
            self._closed.discard(clip.location if clip else None)
            leftovers = list(self._ready.values())
            self._ready.clear()
        for c in leftovers + ([clip] if clip else []):
            if os.path.exists(c.location):
                self._write(c)

    def _mark_ready(self, clip: _Clip) -> Optional[_Clip]:
        if clip.location in self._closed:
            self._closed.discard(clip.location)
            return clip
        self._ready[clip.location] = clip
        return None

    # --------------------------------------------------------------- output
    def _build(self, clip: _Clip) -> dict:
        frames = clip.frames
        t0 = clip.first_pts
        tracks: Dict[int, dict] = {}
        max_in_frame = 0
        frame_out = []

        for idx, (pts, rec) in enumerate(frames):
            offset = (pts - t0) / 1e9
            max_in_frame = max(max_in_frame, len(rec["objects"]))
            for o in rec["objects"]:
                key = o["track_id"] if o["track_id"] is not None else f"untracked-{o['class_id']}"
                t = tracks.get(key)
                if t is None:
                    t = tracks[key] = {
                        "track_id": o["track_id"],
                        "class_id": o["class_id"],
                        "label": o["label"],
                        "first_seen_sec": round(offset, 3),
                        "last_seen_sec": round(offset, 3),
                        "num_frames": 0,
                        "max_confidence": o["confidence"],
                        "first_bbox": o["bbox"],
                        "last_bbox": o["bbox"],
                    }
                t["last_seen_sec"] = round(offset, 3)
                t["num_frames"] += 1
                t["max_confidence"] = max(t["max_confidence"], o["confidence"])
                t["last_bbox"] = o["bbox"]
            if self.metadata_level == "full":
                frame_out.append(
                    {
                        "index": idx,
                        "frame_num": rec["frame_num"],
                        "offset_sec": round(offset, 3),
                        "timestamp": rec["timestamp"],
                        "objects": rec["objects"],
                    }
                )

        start_epoch = frames[0][1]["epoch"] if frames else clip.opened_at
        end_epoch = frames[-1][1]["epoch"] if frames else clip.opened_at
        duration = (frames[-1][0] - t0) / 1e9 if frames else 0.0
        if len(frames) > 1:  # add one frame period so 300 frames @30fps = 10.0s
            duration += (frames[-1][0] - frames[0][0]) / 1e9 / (len(frames) - 1)

        class_counts = Counter(t["label"] for t in tracks.values() if t["track_id"] is not None)
        clip_id = os.path.splitext(os.path.basename(clip.location))[0]
        meta = {
            "schema_version": SCHEMA_VERSION,
            "clip_id": clip_id,
            "camera": {"name": self.camera_name, "source_id": self.source_id, "uri": self.source_uri},
            "video": {
                "file": os.path.basename(clip.location),
                "path": clip.location,
                "container": self.container,
                "codec": "h264",
                "width": self.width,
                "height": self.height,
                "size_bytes": os.path.getsize(clip.location) if os.path.exists(clip.location) else None,
            },
            "start_time": iso_ts(start_epoch),
            "end_time": iso_ts(end_epoch),
            "duration_sec": round(duration, 3),
            "num_frames": len(frames),
            "summary": {
                "unique_objects_by_class": dict(class_counts),
                "max_objects_in_frame": max_in_frame,
                "has_objects": bool(tracks),
                "tracks": list(tracks.values()),
            },
        }
        if self.metadata_level == "full":
            meta["frames"] = frame_out
        return meta

    def _write(self, clip: _Clip) -> None:
        meta = self._build(clip)
        json_path = os.path.splitext(clip.location)[0] + ".json"
        tmp = json_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        os.replace(tmp, json_path)  # atomic: consumers never see half a file

        index_line = {
            k: meta[k] for k in ("clip_id", "start_time", "end_time", "duration_sec", "num_frames")
        }
        index_line["video"] = clip.location
        index_line["metadata"] = json_path
        index_line["unique_objects_by_class"] = meta["summary"]["unique_objects_by_class"]
        with open(self.index_path, "a") as f:
            f.write(json.dumps(index_line, ensure_ascii=False) + "\n")
        self.clips_written += 1
        print(
            f"[clip] {self.camera_name}: {os.path.basename(clip.location)} "
            f"{meta['duration_sec']:.1f}s {meta['num_frames']} frames "
            f"objects={meta['summary']['unique_objects_by_class']}",
            flush=True,
        )
