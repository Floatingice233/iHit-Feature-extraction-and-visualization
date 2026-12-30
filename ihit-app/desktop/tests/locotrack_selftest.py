# -*- coding: utf-8 -*-
"""LocoTrack 设备/前向自检（Windows CUDA、Apple Silicon MPS、Intel CPU 通用）。

用法：
    python desktop/tests/locotrack_selftest.py
    IHIT_LT_DEVICE=cpu python desktop/tests/locotrack_selftest.py --out result.json

脚本会加载正式权重，按自动设备策略跑一个 4 帧 256×256 的极小前向，验证权重、
设备迁移和前向算子都可用；不读取任何视频或患者数据。
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="可选：把结果写为 JSON")
    args = ap.parse_args()

    import torch
    import extract_features as EF

    mps = getattr(torch.backends, "mps", None)
    info = {
        "torch": torch.__version__,
        "requested": os.environ.get("IHIT_LT_DEVICE", "auto"),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_built": bool(mps is not None and mps.is_built()),
        "mps_available": bool(mps is not None and mps.is_available()),
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
    }

    t0 = time.time()
    model = EF._get_locotrack()
    info["load_s"] = round(time.time() - t0, 3)
    device = EF.locotrack_device()
    info["device"] = str(device)

    torch.manual_seed(0)
    video = torch.rand((1, 4, 256, 256, 3), dtype=torch.float32,
                       device=device) * 2.0 - 1.0
    queries = torch.tensor(
        [[[0.0, 128.0, 128.0], [0.0, 100.0, 160.0], [0.0, 90.0, 80.0]]],
        dtype=torch.float32, device=device)
    t0 = time.time()
    with torch.inference_mode():
        out = model(video, queries)
    EF._lt_sync(device)
    info["forward_s"] = round(time.time() - t0, 3)
    tracks = out["tracks"].detach().cpu()
    info["tracks_shape"] = list(tracks.shape)
    info["finite"] = bool(torch.isfinite(tracks).all().item())
    info["device_after"] = EF.locotrack_device_name()
    info["peak_mb"] = round(EF._lt_peak_mb(device), 1)

    text = json.dumps(info, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if not info["finite"] or info["tracks_shape"][-1] != 2:
        raise SystemExit("LocoTrack selftest failed: invalid tracks output")


if __name__ == "__main__":
    main()
