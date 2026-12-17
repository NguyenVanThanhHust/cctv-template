#!/usr/bin/env python3
"""Render a MediaMTX config from streams.yml (one RTSP input -> many RTSP outputs).

usage: render_config.py STREAMS_YML BASE_YML OUT_YML
"""
import os
import re
import shlex
import sys

import yaml

NAME_RE = re.compile(r"^[A-Za-z0-9_\-./]+$")
ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
CODECS = {"libx264", "libx265"}


def expand_env(text):
    return ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), text)


def fail(msg):
    sys.exit(f"[render_config] ERROR: {msg}")


def check_name(name, seen):
    if not name or not NAME_RE.match(str(name)):
        fail(f"invalid path name {name!r} (allowed: letters, digits, _ - . /)")
    if name in seen:
        fail(f"duplicate path name {name!r}")
    seen.add(name)


def ffmpeg_cmd(src, out):
    fps = out.get("fps")
    w, h = out.get("width"), out.get("height")
    codec = out.get("codec", "libx264")
    if codec not in CODECS:
        fail(f"{out['name']}: unsupported codec {codec!r} (use one of {sorted(CODECS)})")
    bitrate = str(out.get("bitrate", "2M"))

    filters = []
    if w or h:
        filters.append(f"scale={w or -2}:{h or -2}:flags=bilinear")
    if fps:
        filters.append(f"fps={fps}")
    filters.append("format=yuv420p")

    gop = out.get("gop") or (int(fps) * 2 if fps else 50)
    args = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin",
        "-rtsp_transport", "tcp", "-i", f"rtsp://127.0.0.1:$RTSP_PORT/{src}",
        "-map", "0:v:0",
    ]
    args += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "64k"] if out.get("audio") else ["-an"]
    args += [
        "-vf", ",".join(filters),
        "-c:v", codec, "-preset", out.get("preset", "veryfast"), "-tune", "zerolatency",
        "-b:v", bitrate, "-maxrate", bitrate, "-bufsize", bitrate,
        "-g", str(gop), "-bf", "0",
    ]
    if codec == "libx265":
        args += ["-tag:v", "hvc1"]
    args += [str(a) for a in out.get("extra_args", [])]
    args += ["-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://127.0.0.1:$RTSP_PORT/$MTX_PATH"]
    # MediaMTX splits the command itself (no shell): quote, but keep $VARS for it to expand.
    return " ".join(a if a.startswith("rtsp://") else shlex.quote(a) for a in args)


def build_auth(auth):
    users = [{
        # The relay itself (copy-mode pulls, ffmpeg publishers, healthcheck).
        "user": "any", "pass": "", "ips": ["127.0.0.1", "::1"],
        "permissions": [{"action": a} for a in ("publish", "read", "api", "metrics")],
    }]
    ru, rp = (auth or {}).get("read_user"), (auth or {}).get("read_pass")
    if ru:
        if not rp:
            fail("auth.read_user is set but auth.read_pass is empty")
        users.append({"user": ru, "pass": rp, "ips": [], "permissions": [{"action": "read"}]})
    else:
        users.append({"user": "any", "pass": "", "ips": [], "permissions": [{"action": "read"}]})
    return users


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    streams_path, base_path, out_path = sys.argv[1:]
    with open(streams_path) as f:
        spec = yaml.safe_load(expand_env(f.read())) or {}
    with open(base_path) as f:
        cfg = yaml.safe_load(f) or {}

    streams = spec.get("streams") or []
    if not streams:
        fail("no streams defined")

    paths, seen, summary = {}, set(), []
    for s in streams:
        name, url = s.get("name"), s.get("url")
        check_name(name, seen)
        if not url or not re.match(r"^rtsps?://", url):
            fail(f"{name}: url must be rtsp:// or rtsps:// (got {url!r})")
        paths[name] = {
            "source": url,
            "rtspTransport": s.get("transport", "tcp"),
            "sourceOnDemand": bool(s.get("on_demand", False)),
        }
        summary.append((name, "input"))

        for out in s.get("outputs") or []:
            oname, mode = out.get("name"), out.get("mode", "copy")
            check_name(oname, seen)
            on_demand = bool(out.get("on_demand", mode == "copy"))
            if mode == "copy":
                # MediaMTX pulls from itself: one camera connection, N independent paths.
                paths[oname] = {
                    "source": f"rtsp://127.0.0.1:8554/{name}",
                    "rtspTransport": "tcp",
                    "sourceOnDemand": on_demand,
                }
            elif mode == "transcode":
                cmd = ffmpeg_cmd(name, out)
                p = {"source": "publisher"}
                if on_demand:
                    p.update(runOnDemand=cmd, runOnDemandRestart=True,
                             runOnDemandStartTimeout="20s", runOnDemandCloseAfter="10s")
                else:
                    p.update(runOnInit=cmd, runOnInitRestart=True)
                paths[oname] = p
            else:
                fail(f"{oname}: mode must be 'copy' or 'transcode' (got {mode!r})")
            summary.append((oname, f"{mode}{' (on demand)' if on_demand else ''} <- {name}"))

    cfg["authInternalUsers"] = build_auth(spec.get("auth"))
    cfg["paths"] = paths

    # Copy-mode outputs pull from 127.0.0.1:8554, so the RTSP port is fixed inside the container.
    if cfg.get("rtspAddress", ":8554") != ":8554":
        fail("keep rtspAddress at :8554 inside the container; change the published host port instead")

    with open(out_path, "w") as f:
        f.write("# GENERATED by render_config.py from streams.yml - do not edit\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)

    host = os.environ.get("RELAY_PUBLIC_HOST", "<host>")
    port = os.environ.get("RELAY_RTSP_PORT", "8554")
    print("[render_config] paths:")
    for n, desc in summary:
        print(f"  rtsp://{host}:{port}/{n:<24} {desc}")


if __name__ == "__main__":
    main()
