"""Export a D-FINE checkpoint to a DeepStream-friendly ONNX.

The official tools/deployment/export_onnx.py has 2 inputs (images, orig_target_sizes) and
3 outputs (labels int64, boxes, scores). nvinfer feeds only one input and prefers float
outputs, so this wrapper:
  * input  : images  [B, 3, H, W]  float RGB 0..1, plain resize (no letterbox)
  * output : output  [B, 300, 6]   float  x1, y1, x2, y2 (network-input pixels), score, label
The D-FINE postprocessor (sigmoid + top-k over queries x classes) runs inside the graph with
orig_target_sizes fixed to (W, H), so boxes come out in network pixels and need no NMS.

Run (needs the D-FINE repo + torch):
  python tools/export_dfine_onnx.py --repo /path/to/D-FINE \
      -c configs/dfine/objects365/dfine_hgnetv2_m_obj2coco.yml \
      -r dfine_m_obj2coco.pth -o models/dfine/dfine_m_obj2coco.onnx
"""
import argparse
import inspect
import os
import sys

import torch
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="D-FINE source tree (contains src/)")
    ap.add_argument("-c", "--config", required=True, help="D-FINE yml, relative to --repo or absolute")
    ap.add_argument("-r", "--resume", required=True, help="checkpoint .pth")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.repo))
    from src.core import YAMLConfig  # noqa: E402

    cfg_path = args.config if os.path.isabs(args.config) else os.path.join(args.repo, args.config)
    cfg = YAMLConfig(cfg_path, resume=args.resume)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)

    h, w = cfg.yaml_cfg.get("eval_spatial_size", [640, 640])

    class DeepStreamDFINE(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()
            self.register_buffer("size", torch.tensor([[w, h]], dtype=torch.float32))

        def forward(self, images):
            labels, boxes, scores = self.post(self.model(images), self.size.expand(images.shape[0], 2))
            return torch.cat([boxes, scores.unsqueeze(-1), labels.unsqueeze(-1).float()], dim=-1)

    model = DeepStreamDFINE().eval()
    # trace with batch > 1: the decoder has a python branch on batch size, and tracing with
    # batch 1 bakes in a graph that fails for batch >= 2 (one source per batch slot in DeepStream)
    data = torch.rand(2, 3, h, w)
    with torch.no_grad():
        out = model(data)
    print(f"[export] {os.path.basename(args.resume)}: input {tuple(data.shape)} -> output {tuple(out.shape)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    # TorchScript exporter: the dynamo exporter gives wrong D-FINE scores (see upstream note)
    kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        model, (data,), args.output,
        input_names=["images"], output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        opset_version=args.opset, do_constant_folding=True, **kw,
    )
    try:
        import onnx
        import onnxsim
        m, ok = onnxsim.simplify(onnx.load(args.output))
        if ok:
            onnx.save(m, args.output)
            print("[export] simplified with onnxsim")
    except ImportError:
        pass

    # sanity check vs PyTorch: compare the detections above 0.3 (rows can be ordered
    # differently on score ties, so match boxes instead of comparing row by row)
    try:
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        for b in (1, 2):
            ref = model(data[:b]).detach().numpy()
            got = sess.run(None, {"images": data[:b].numpy()})[0]
            worst = 0.0
            for r, g in zip(ref, got):
                r, g = r[r[:, 4] > 0.3], g[g[:, 4] > 0.3]
                if len(r) != len(g):
                    worst = float("inf")
                    break
                for row in r:
                    worst = max(worst, float(np.abs(g[:, :5] - row[:5]).sum(1).min()) if len(g) else 0.0)
            print(f"[export] onnxruntime vs torch, batch {b}: max detection mismatch {worst:.2e}")
    except ImportError:
        print("[export] onnxruntime not installed, skipped numeric check")
    print(f"[export] wrote {args.output}")


if __name__ == "__main__":
    main()
