import os
import gc
import time
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(rel_path: str, alias: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(alias, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(backbone_name: str, neck_name: str):
    _load("Core/Custom Modules.py", "custom_modules")
    base_cfg = _load("Core/Base Config.py", "base_config")
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    backbone_cfg, neck_cfg = model_defs.get_backbone_and_neck(backbone_name, neck_name, pretrained=False)
    cfg = base_cfg.build_config(backbone_cfg, neck_cfg, work_dir="/tmp/mmdet_bench", epochs=1, vis_name="bench")
    model = MODELS.build(cfg.model)
    model.eval()
    return model


def compute_gflops(model, img_size: int):
    from mmengine.analysis import get_model_complexity_info

    class FeatureWrapper(torch.nn.Module):
        def __init__(self, det):
            super().__init__()
            self.det = det

        def forward(self, x):
            return self.det.extract_feat(x)

    wrapper = FeatureWrapper(model).eval()
    res = get_model_complexity_info(wrapper, input_shape=(3, img_size, img_size), show_table=False, show_arch=False)
    return float(res["flops"]) / 1e9


def measure_latency(model, img_size: int, device: str, warmup: int = 10, iters: int = 50):
    from mmdet.structures import DetDataSample

    dummy_img = torch.randn(1, 3, img_size, img_size, device=device)
    sample = DetDataSample()
    sample.set_metainfo(
        dict(
            img_shape=(img_size, img_size),
            ori_shape=(img_size, img_size),
            pad_shape=(img_size, img_size),
            scale_factor=(1.0, 1.0),
        )
    )
    samples = [sample]

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            model.predict(dummy_img, samples)
        torch.cuda.synchronize()

        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model.predict(dummy_img, samples)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    mean_ms = float(np.mean(times_ms))
    std_ms = float(np.std(times_ms))
    return mean_ms, std_ms, 1000.0 / mean_ms, peak_mb


def main():
    parser = argparse.ArgumentParser(description="Benchmark parameters, GFLOPs, latency, FPS, and VRAM for K1-K9.")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "Efficiency Benchmark"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    rows = []
    for cid, backbone, neck in model_defs.COMBINATIONS:
        model = build_model(backbone, neck).to(device)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        gflops = compute_gflops(model, args.img_size)
        mean_ms, std_ms, fps, peak_mb = measure_latency(model, args.img_size, device, iters=args.iters)

        rows.append(
            {
                "ID": cid,
                "Backbone": backbone,
                "Neck": neck,
                "Input Size": f"{args.img_size}x{args.img_size}",
                "Params (M)": round(params_m, 2),
                "GFLOPs": round(gflops, 2),
                "Latency Mean (ms)": round(mean_ms, 2),
                "Latency Std (ms)": round(std_ms, 2),
                "FPS": round(fps, 2),
                "Peak VRAM (MB)": round(peak_mb, 1),
                "GPU": gpu_name,
            }
        )
        print(f"{cid} ({backbone} + {neck}): {params_m:.2f}M | {gflops:.2f} GFLOPs | {mean_ms:.2f} ms ({fps:.2f} FPS) | {peak_mb:.1f} MB")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_csv = os.path.join(args.output_dir, f"Benchmark Efficiency {args.img_size}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved benchmark results to {out_csv}")


if __name__ == "__main__":
    main()
