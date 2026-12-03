import os
import gc
import glob
import json
import time
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(rel_path: str, alias: str):
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(alias, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _patch_torch_load():
    orig = torch.load

    def wrapped(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig(*args, **kwargs)

    torch.load = wrapped


def read_per_epoch_val(work_dir: str):
    rows = {}
    for fpath in sorted(glob.glob(os.path.join(work_dir, "*/vis_data/scalars.json"))):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue
                if "coco/segm_mAP_50" in entry and "step" in entry:
                    ep = int(entry["step"])
                    rows[ep] = {
                        "epoch": ep,
                        "val_segm_mAP_50": float(entry["coco/segm_mAP_50"]),
                        "val_segm_mAP": float(entry.get("coco/segm_mAP", np.nan)),
                        "val_bbox_mAP_50": float(entry.get("coco/bbox_mAP_50", np.nan)),
                    }
    return [rows[k] for k in sorted(rows.keys())]


def run_combo(cid, backbone, neck, epochs, val_interval, seed, out_root):
    _patch_torch_load()
    _load("Core/Custom Modules.py", "custom_modules")
    base_cfg = _load("Core/Base Config.py", "base_config")
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    from mmdet.utils import register_all_modules
    from mmengine.runner import Runner

    register_all_modules(init_default_scope=True)

    data_root = str(PROJECT_ROOT / "Data" / "Pilot Dataset")
    work_dir = os.path.join(out_root, cid)
    os.makedirs(work_dir, exist_ok=True)

    backbone_cfg, neck_cfg = model_defs.get_backbone_and_neck(backbone, neck, pretrained=True)
    cfg = base_cfg.build_config(
        backbone_cfg=backbone_cfg,
        neck_cfg=neck_cfg,
        work_dir=work_dir,
        epochs=epochs,
        vis_name=f"pilot_{cid}",
        data_root=data_root,
        classes=("PotholeDetection",),
    )

    cfg.train_dataloader.batch_size = 2
    cfg.optim_wrapper = dict(
        type="AmpOptimWrapper",
        loss_scale="dynamic",
        accumulative_counts=2,
        optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
    )
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=epochs, val_interval=val_interval)
    cfg.default_hooks.checkpoint = dict(
        type="CheckpointHook",
        interval=val_interval,
        max_keep_ckpts=1,
        save_best="coco/segm_mAP_50",
        rule="greater",
    )
    cfg.randomness = dict(seed=seed, deterministic=False)

    t0 = time.time()
    runner = Runner.from_cfg(cfg)
    runner.train()
    elapsed_min = (time.time() - t0) / 60.0

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_rows = read_per_epoch_val(work_dir)
    for r in val_rows:
        r.update({"id": cid, "backbone": backbone, "neck": neck, "train_min": round(elapsed_min, 2)})
    print(f"[{cid}] {backbone} + {neck} finished in {elapsed_min:.1f} min")
    return val_rows


def summarize_rank_stability(df: pd.DataFrame, out_root: str):
    ep15 = df[df["epoch"] == 15].set_index("id")
    ep30 = df[df["epoch"] == 30].set_index("id")
    common = [c for c in ep15.index if c in ep30.index]
    if len(common) < 3:
        return

    s15 = ep15.loc[common, "val_segm_mAP_50"]
    s30 = ep30.loc[common, "val_segm_mAP_50"]
    rho, p_rho = stats.spearmanr(s15, s30)
    tau, p_tau = stats.kendalltau(s15, s30)

    summary_rows = []
    r15 = s15.rank(ascending=False, method="min").astype(int)
    r30 = s30.rank(ascending=False, method="min").astype(int)
    for cid in common:
        sub = df[df["id"] == cid]
        summary_rows.append(
            {
                "id": cid,
                "backbone": sub["backbone"].iloc[0],
                "neck": sub["neck"].iloc[0],
                "ep15_map50": round(float(s15[cid]), 4),
                "rank_15": int(r15[cid]),
                "ep30_map50": round(float(s30[cid]), 4),
                "rank_30": int(r30[cid]),
                "best_map50": round(float(sub["val_segm_mAP_50"].max()), 4),
                "delta_30_15": round(float(s30[cid] - s15[cid]), 4),
            }
        )

    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(os.path.join(out_root, "Pilot Rank Stability.csv"), index=False)
    print(f"Spearman rho = {rho:.4f} (p = {p_rho:.5f}) | Kendall tau = {tau:.4f} (p = {p_tau:.5f})")


def main():
    parser = argparse.ArgumentParser(description="Run 30-epoch pilot experiment across K1-K9.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--val-interval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "Pilot Experiment"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    all_rows = []
    for cid, backbone, neck in model_defs.COMBINATIONS:
        all_rows.extend(run_combo(cid, backbone, neck, args.epochs, args.val_interval, args.seed, args.output_dir))

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.output_dir, "Pilot Per Epoch Metrics.csv"), index=False)
    summarize_rank_stability(df, args.output_dir)


if __name__ == "__main__":
    main()
