"""Source bins: RTSP / file (nvurisrcbin) and V4L2 camera.

Every bin exposes a single ghost pad "src" producing video/x-raw(memory:NVMM),
ready to be linked to an nvstreammux sink pad.
"""
import os
import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402


def normalize_uri(uri: str) -> str:
    """Turn a user-provided source string into rtsp://, file:// or v4l2:// form."""
    if uri.startswith(("rtsp://", "rtsps://", "file://", "http://", "https://", "v4l2://")):
        return uri
    if uri.startswith("/dev/video"):
        return "v4l2://" + uri
    return "file://" + os.path.abspath(uri)


def _on_decoder_pad_added(_decodebin, pad, bin_):
    caps = pad.get_current_caps() or pad.query_caps(None)
    name = caps.get_structure(0).get_name()
    if not name.startswith("video"):
        return
    if not caps.get_features(0).contains("memory:NVMM"):
        sys.stderr.write(f"[{bin_.get_name()}] decoder did not pick an NVIDIA decoder, caps={caps}\n")
        return
    ghost = bin_.get_static_pad("src")
    if not ghost.get_target():
        ghost.set_target(pad)


def _on_child_added(_proxy, obj, name, cfg):
    # Nested decodebins: keep hooking. rtspsrc/source: apply latency + drop late packets.
    if "decodebin" in name:
        obj.connect("child-added", _on_child_added, cfg)
    if obj.find_property("drop-on-latency") is not None:
        obj.set_property("drop-on-latency", True)


def _make_uri_bin(index: int, uri: str, cfg: dict) -> Gst.Bin:
    bin_ = Gst.Bin.new(f"source-bin-{index:02d}")
    src = Gst.ElementFactory.make("nvurisrcbin", f"uri-src-{index:02d}")
    if not src:
        raise RuntimeError("Unable to create nvurisrcbin")
    src.set_property("uri", uri)
    src.set_property("gpu-id", cfg["gpu_id"])
    if uri.startswith("rtsp"):
        rtsp = cfg["rtsp"]
        src.set_property("latency", rtsp["latency_ms"])
        src.set_property("rtsp-reconnect-interval", rtsp["reconnect_interval_sec"])
        src.set_property("rtsp-reconnect-attempts", rtsp["reconnect_attempts"])
        src.set_property("select-rtp-protocol", 4)  # TCP only: far fewer artifacts on lossy links
    src.connect("pad-added", _on_decoder_pad_added, bin_)
    src.connect("child-added", _on_child_added, cfg)
    bin_.add(src)
    bin_.add_pad(Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC))
    return bin_


def _make_v4l2_bin(index: int, device: str, cfg: dict) -> Gst.Bin:
    cam = cfg["camera"]
    bin_ = Gst.Bin.new(f"source-bin-{index:02d}")

    def make(factory, name):
        el = Gst.ElementFactory.make(factory, f"{name}-{index:02d}")
        if not el:
            raise RuntimeError(f"Unable to create {factory}")
        bin_.add(el)
        return el

    src = make("v4l2src", "v4l2-src")
    src.set_property("device", device)
    caps = make("capsfilter", "v4l2-caps")
    media = "image/jpeg" if cam["format"] == "mjpeg" else "video/x-raw"
    caps_str = f"{media},width={cam['width']},height={cam['height']}"
    if cam.get("fps"):  # 0/None = let the camera pick (many webcams do 30fps only in MJPEG)
        caps_str += f",framerate={cam['fps']}/1"
    caps.set_property("caps", Gst.Caps.from_string(caps_str))
    chain = [src, caps]
    if cam["format"] == "mjpeg":
        chain.append(make("jpegdec", "jpegdec"))
    chain.append(make("videoconvert", "cpu-conv"))
    nvconv = make("nvvideoconvert", "nv-conv")
    nvconv.set_property("gpu-id", cfg["gpu_id"])
    chain.append(nvconv)
    nvcaps = make("capsfilter", "nvmm-caps")
    nvcaps.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM),format=NV12"))
    chain.append(nvcaps)

    for a, b in zip(chain, chain[1:]):
        if not a.link(b):
            raise RuntimeError(f"Failed to link {a.get_name()} -> {b.get_name()}")
    bin_.add_pad(Gst.GhostPad.new("src", nvcaps.get_static_pad("src")))
    return bin_


def create_source_bin(index: int, uri: str, cfg: dict) -> Gst.Bin:
    uri = normalize_uri(uri)
    if uri.startswith("v4l2://"):
        return _make_v4l2_bin(index, uri[len("v4l2://"):], cfg)
    return _make_uri_bin(index, uri, cfg)


def is_live(uri: str) -> bool:
    return normalize_uri(uri).startswith(("rtsp", "v4l2", "http"))
