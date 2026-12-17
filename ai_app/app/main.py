#!/usr/bin/env python3
"""DeepStream CCTV clip recorder.

  sources (RTSP / file / V4L2) -> nvstreammux -> nvinfer (YOLOv7) -> nvtracker -> nvstreamdemux
      per camera: [probe: collect metadata] -> nvvideoconvert -> (nvdsosd) -> nvv4l2h264enc
                  -> h264parse -> splitmuxsink   ==> <cam>_<time>_<n>.mp4 + <cam>_<time>_<n>.json

Run from the ai_app folder:
  python3 -m app.main -c configs/app_config.yml
  python3 -m app.main -i rtsp://user:pass@cam/stream -i /dev/video0 --clip-duration 15
"""
import argparse
import copy
import os
import signal
import sys
import time

import gi
import yaml

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

import pyds  # noqa: E402

from app.clip_writer import ClipMetadataWriter, iso_ts, mask_credentials  # noqa: E402
from app.sources import create_source_bin, is_live, normalize_uri  # noqa: E402

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNTRACKED_ID = 0xFFFFFFFFFFFFFFFF


# --------------------------------------------------------------------------- config
def load_config(argv=None) -> dict:
    p = argparse.ArgumentParser(description="DeepStream CCTV short-clip + metadata recorder")
    p.add_argument("-c", "--config", default=os.path.join(APP_DIR, "configs", "app_config.yml"))
    p.add_argument("-i", "--input", action="append",
                   help="source (rtsp://, file path/uri, /dev/videoN). Repeatable; replaces config sources")
    p.add_argument("-n", "--name", action="append", help="camera name for each -i (same order)")
    p.add_argument("-o", "--output-dir")
    p.add_argument("--clip-duration", type=float, help="seconds per clip")
    p.add_argument("--container", choices=["mp4", "mkv"])
    p.add_argument("--metadata-level", choices=["full", "summary"])
    p.add_argument("--draw-osd", action="store_true", default=None, help="burn bboxes into clips")
    p.add_argument("--model", help="shortcut for --pgie-config configs/pgie_<MODEL>.txt (yolov7, dfine)")
    p.add_argument("--pgie-config")
    p.add_argument("--gop", type=int, help="encoder keyframe interval in frames (0 = auto)")
    args = p.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.input:
        names = args.name or []
        cfg["sources"] = [
            {"name": names[i] if i < len(names) else f"cam{i + 1:02d}", "uri": uri}
            for i, uri in enumerate(args.input)
        ]
    out = cfg["output"]
    if args.output_dir:
        out["dir"] = args.output_dir
    if args.clip_duration:
        out["clip_duration_sec"] = args.clip_duration
    if args.container:
        out["container"] = args.container
    if args.metadata_level:
        out["metadata_level"] = args.metadata_level
    if args.draw_osd is not None:
        out["draw_osd"] = True
    if args.gop is not None:
        cfg["encoder"]["iframe_interval"] = args.gop
    if args.model:
        cfg["inference"]["pgie_config"] = os.path.join("configs", f"pgie_{args.model}.txt")
        if not os.path.exists(os.path.join(APP_DIR, cfg["inference"]["pgie_config"])):
            p.error(f"unknown model '{args.model}': {cfg['inference']['pgie_config']} not found")
    if args.pgie_config:
        cfg["inference"]["pgie_config"] = args.pgie_config

    # relative paths are relative to ai_app/
    def resolve(path):
        return os.path.normpath(path if os.path.isabs(path) else os.path.join(APP_DIR, path))

    out["dir"] = resolve(out["dir"])
    cfg["inference"]["pgie_config"] = resolve(cfg["inference"]["pgie_config"])
    if not cfg.get("sources"):
        p.error("no sources: give -i or set `sources` in the config")
    return cfg


# --------------------------------------------------------------------------- helpers
def make(factory: str, name: str, **props) -> Gst.Element:
    el = Gst.ElementFactory.make(factory, name)
    if not el:
        raise RuntimeError(f"Unable to create {factory} ({name})")
    for k, v in props.items():
        el.set_property(k.replace("_", "-"), v)
    return el


def link_many(*elements):
    for a, b in zip(elements, elements[1:]):
        if not a.link(b):
            raise RuntimeError(f"Failed to link {a.get_name()} -> {b.get_name()}")


def frame_record(frame_meta) -> dict:
    """Convert one NvDsFrameMeta into a plain dict."""
    objects = []
    l_obj = frame_meta.obj_meta_list
    while l_obj is not None:
        try:
            obj = pyds.NvDsObjectMeta.cast(l_obj.data)
        except StopIteration:
            break
        r = obj.rect_params
        objects.append({
            "track_id": None if obj.object_id == UNTRACKED_ID else int(obj.object_id),
            "class_id": int(obj.class_id),
            "label": obj.obj_label,
            "confidence": round(float(obj.confidence), 4),
            "tracker_confidence": round(float(obj.tracker_confidence), 4),
            "bbox": [round(r.left, 1), round(r.top, 1), round(r.width, 1), round(r.height, 1)],  # l,t,w,h
        })
        try:
            l_obj = l_obj.next
        except StopIteration:
            break
    # ntp_timestamp = system time (ns) when the frame entered nvstreammux (or camera NTP if available)
    epoch = frame_meta.ntp_timestamp / 1e9 if frame_meta.ntp_timestamp else time.time()
    return {
        "frame_num": int(frame_meta.frame_num),
        "epoch": epoch,
        "timestamp": iso_ts(epoch),
        "objects": objects,
    }


def metadata_probe(pad, info, writer: ClipMetadataWriter):
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
    if batch_meta is None:
        return Gst.PadProbeReturn.OK
    l_frame = batch_meta.frame_meta_list
    while l_frame is not None:  # after nvstreamdemux there is exactly one frame
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break
        writer.add_frame(buf.pts, frame_record(frame_meta))
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    return Gst.PadProbeReturn.OK


def on_format_location_full(_splitmux, fragment_id, first_sample, writer: ClipMetadataWriter):
    buf = first_sample.get_buffer() if first_sample else None
    first_pts = buf.pts if buf is not None else 0
    return writer.next_location(fragment_id, first_pts, time.time())


# --------------------------------------------------------------------------- pipeline
class ClipRecorderApp:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.loop = GLib.MainLoop()
        self.pipeline = Gst.Pipeline.new("cctv-clip-recorder")
        self.writers = {}      # splitmuxsink name -> writer
        self.branch_heads = []  # per-camera queue sink pads (EOS is injected here on stop)
        self.stop_requested_at = None
        self.active_branches = 0
        self.live = any(is_live(s["uri"]) for s in cfg["sources"])

    def build(self):
        cfg = self.cfg
        n = len(cfg["sources"])
        mux_cfg, inf = cfg["streammux"], cfg["inference"]
        gpu = cfg["gpu_id"]

        streammux = make(
            "nvstreammux", "streammux",
            batch_size=n, width=mux_cfg["width"], height=mux_cfg["height"],
            batched_push_timeout=mux_cfg["batched_push_timeout_us"], live_source=self.live,
            gpu_id=gpu, attach_sys_ts=True,
        )
        pgie = make("nvinfer", "pgie", config_file_path=inf["pgie_config"], batch_size=n, gpu_id=gpu)
        tracker = make(
            "nvtracker", "tracker",
            ll_lib_file=inf["tracker_lib"], ll_config_file=inf["tracker_config"],
            tracker_width=inf["tracker_width"], tracker_height=inf["tracker_height"], gpu_id=gpu,
        )
        demux = make("nvstreamdemux", "demux")
        for el in (streammux, pgie, tracker, demux):
            self.pipeline.add(el)
        link_many(streammux, pgie, tracker, demux)

        for i, src in enumerate(cfg["sources"]):
            src_bin = create_source_bin(i, src["uri"], cfg)
            self.pipeline.add(src_bin)
            if src_bin.get_static_pad("src").link(streammux.request_pad_simple(f"sink_{i}")) != Gst.PadLinkReturn.OK:
                raise RuntimeError(f"Failed to link source {i} to streammux")
            self._build_record_branch(i, src, demux)

    def _build_record_branch(self, i: int, src: dict, demux: Gst.Element):
        cfg, out, enc = self.cfg, self.cfg["output"], self.cfg["encoder"]
        gpu = cfg["gpu_id"]
        name = src["name"]
        writer = ClipMetadataWriter(
            source_id=i, camera_name=name, source_uri=normalize_uri(src["uri"]),
            output_dir=out["dir"], container=out["container"],
            width=cfg["streammux"]["width"], height=cfg["streammux"]["height"],
            metadata_level=out["metadata_level"],
        )

        chain = [make("queue", f"rec-queue-{i}", max_size_buffers=60, max_size_bytes=0, max_size_time=0)]
        if out["draw_osd"]:
            chain += [
                make("nvvideoconvert", f"osd-conv-{i}", gpu_id=gpu),
                make("capsfilter", f"osd-caps-{i}",
                     caps=Gst.Caps.from_string("video/x-raw(memory:NVMM),format=RGBA")),
                make("nvdsosd", f"osd-{i}", gpu_id=gpu, display_text=True),
            ]
        # nvv4l2h264enc reads the GOP only at start-up and ignores splitmuxsink's keyframe
        # requests, so clips end on the last keyframe before clip_duration: keep the GOP short.
        gop = enc.get("iframe_interval") or 0
        if not gop:
            cam_fps = cfg["camera"].get("fps") if normalize_uri(src["uri"]).startswith("v4l2") else 0
            gop = int(cam_fps) if cam_fps else 15
        encoder = make("nvv4l2h264enc", f"encoder-{i}", bitrate=enc["bitrate"],
                       iframeinterval=gop, idrinterval=gop)
        if encoder.find_property("gpu-id"):            # dGPU only
            encoder.set_property("gpu-id", gpu)
        if encoder.find_property("insert-sps-pps"):    # Jetson only
            encoder.set_property("insert-sps-pps", True)
        chain += [
            make("nvvideoconvert", f"enc-conv-{i}", gpu_id=gpu),
            make("capsfilter", f"enc-caps-{i}",
                 caps=Gst.Caps.from_string("video/x-raw(memory:NVMM),format=I420")),
            encoder,
            # re-sends SPS/PPS before every keyframe so each clip is decodable on its own
            make("h264parse", f"h264parse-{i}", config_interval=-1),
        ]
        splitmux = make(
            "splitmuxsink", f"splitmux-{i}",
            max_size_time=int(out["clip_duration_sec"] * Gst.SECOND),
            send_keyframe_requests=True,
        )
        if out["container"] == "mkv":
            splitmux.set_property("muxer", make("matroskamux", f"mkvmux-{i}"))
        splitmux.connect("format-location-full", on_format_location_full, writer)
        chain.append(splitmux)

        for el in chain:
            self.pipeline.add(el)
        link_many(*chain)

        demux_pad = demux.request_pad_simple(f"src_{i}")
        if demux_pad.link(chain[0].get_static_pad("sink")) != Gst.PadLinkReturn.OK:
            raise RuntimeError(f"Failed to link demux src_{i}")
        # probe on the queue's sink: per-camera buffer, same PTS the encoder/splitmux will see
        head = chain[0].get_static_pad("sink")
        head.add_probe(Gst.PadProbeType.BUFFER, metadata_probe, writer)
        head.add_probe(Gst.PadProbeType.EVENT_DOWNSTREAM, self._branch_eos_probe, (writer, demux_pad, chain))
        self.writers[splitmux.get_name()] = writer
        self.branch_heads.append(head)
        self.active_branches += 1

    def _branch_eos_probe(self, pad, info, data):
        """splitmuxsink asserts (crashes) on EOS before its first buffer. If a camera never
        delivered a frame (dead camera, bad caps, empty file), drop the EOS and remove the branch."""
        event = info.get_event()
        if event.type != Gst.EventType.EOS:
            return Gst.PadProbeReturn.OK
        writer, demux_pad, chain = data
        if writer.frames_seen > 0:
            return Gst.PadProbeReturn.OK
        print(f"[app] {writer.camera_name}: ended without any frame, removing its recorder", flush=True)
        GLib.idle_add(self._remove_branch, demux_pad, chain)
        return Gst.PadProbeReturn.DROP

    def _remove_branch(self, demux_pad, chain):
        demux_pad.unlink(chain[0].get_static_pad("sink"))
        for el in chain:
            el.set_state(Gst.State.NULL)
            self.pipeline.remove(el)
        self.branch_heads = [p for p in self.branch_heads if p.get_parent() is not None]
        self.active_branches -= 1
        if self.active_branches == 0:
            print("[app] no recorder left")
            self.loop.quit()
        return False

    # ------------------------------------------------------------------ runtime
    def on_bus_message(self, _bus, msg):
        t = msg.type
        if t == Gst.MessageType.ELEMENT:
            s = msg.get_structure()
            if s and s.get_name() == "splitmuxsink-fragment-closed":
                writer = self.writers.get(msg.src.get_name())
                if writer:
                    writer.on_fragment_closed(s.get_string("location"))
        elif t == Gst.MessageType.EOS:
            print("[app] end of stream")
            self.loop.quit()
        elif t == Gst.MessageType.WARNING:
            err, dbg = msg.parse_warning()
            print(f"[warn] {msg.src.get_name()}: {err.message}", file=sys.stderr)
        elif t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print(f"[error] {msg.src.get_name()}: {err.message}\n{dbg}", file=sys.stderr)
            # nvurisrcbin reconnects RTSP by itself; don't tear down the whole pipeline for it
            if self._from_rtsp_source(msg.src):
                return True
            self.request_stop()
        return True

    def _from_rtsp_source(self, obj) -> bool:
        while obj is not None:
            if obj.get_name().startswith("source-bin-"):
                idx = int(obj.get_name().rsplit("-", 1)[1])
                return normalize_uri(self.cfg["sources"][idx]["uri"]).startswith("rtsp")
            obj = obj.get_parent()
        return False

    def request_stop(self, *_):
        now = time.monotonic()
        if self.stop_requested_at is not None:
            if now - self.stop_requested_at > 2:   # a real second Ctrl+C, not a duplicate signal
                print("[app] forced exit")
                self.loop.quit()
            return True
        self.stop_requested_at = now
        print("[app] stopping: finalizing current clips (Ctrl+C again to force)", flush=True)
        # Inject EOS straight into every recording branch instead of the sources: it works even
        # while an RTSP source is disconnected/reconnecting and EOS would never come downstream.
        for pad in self.branch_heads:
            pad.send_event(Gst.Event.new_eos())
        GLib.timeout_add_seconds(10, self._stop_timeout)
        return True

    def _stop_timeout(self):
        print("[app] EOS not completed in 10s, exiting", file=sys.stderr)
        self.loop.quit()
        return False

    def run(self):
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_bus_message)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self.request_stop)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self.request_stop)

        print(f"[app] {len(self.cfg['sources'])} source(s) -> {self.cfg['output']['dir']}")
        for s in self.cfg["sources"]:
            print(f"   - {s['name']}: {mask_credentials(s['uri'])}")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            print("[error] pipeline failed to start: check that every source exists/is reachable "
                  "and the model/parser files are built", file=sys.stderr)
            self.pipeline.set_state(Gst.State.NULL)
            sys.exit(1)
        try:
            self.loop.run()
        finally:
            self.pipeline.set_state(Gst.State.NULL)
            for w in self.writers.values():
                w.finish()
            total = sum(w.clips_written for w in self.writers.values())
            print(f"[app] done, {total} clip(s) written")


def main(argv=None):
    cfg = load_config(argv)
    Gst.init(None)
    app = ClipRecorderApp(copy.deepcopy(cfg))
    app.build()
    app.run()


if __name__ == "__main__":
    main()
