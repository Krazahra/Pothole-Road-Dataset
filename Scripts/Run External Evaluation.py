import os
import gc
import time
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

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


def _trapz(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def build_detector(model_id: str, ckpt_path: str, img_scale: int = 800, device: str = "cuda:0"):
    _patch_torch_load()
    _load("Core/Custom Modules.py", "custom_modules")
    base_cfg = _load("Core/Base Config.py", "base_config")
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    backbone_name = "ResNet-50" if model_id == "K1" else "Swin-T"
    backbone_cfg, neck_cfg = model_defs.get_backbone_and_neck(backbone_name, "FPN", pretrained=False)

    cfg = base_cfg.build_config(backbone_cfg, neck_cfg, work_dir="/tmp/mmdet_ext_eval", epochs=1, vis_name="ext")
    cfg.test_dataloader = dict(
        dataset=dict(
            type="CocoDataset",
            metainfo=dict(classes=("pth",)),
            pipeline=[
                dict(type="LoadImageFromFile"),
                dict(type="Resize", scale=(img_scale, img_scale), keep_ratio=True),
                dict(type="Pad", size_divisor=32),
                dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
            ],
        )
    )
    cfg.model.test_cfg.rcnn.score_thr = 0.001
    cfg.model.test_cfg.rcnn.nms = dict(type="soft_nms", iou_threshold=0.5, min_score=0.001)
    model = init_detector(cfg, ckpt_path, device=device)
    model.eval()
    return model


def compute_metrics(df_gt: pd.DataFrame, scores: np.ndarray, thr: float):
    y_true = (df_gt["gt_binary"].values == "pothole").astype(int)
    y_pred = (scores >= thr).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())

    acc = (tp + tn) / len(df_gt) * 100.0
    prec = tp / max(tp + fp, 1) * 100.0
    rec = tp / max(tp + fn, 1) * 100.0
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    spec = tn / max(tn + fp, 1) * 100.0
    bal_acc = 0.5 * (rec + spec)
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / np.sqrt(denom) if denom > 0 else 0.0

    order = np.argsort(-scores)
    yt = y_true[order]
    tps = np.cumsum(yt)
    fps = np.cumsum(1 - yt)
    tpr = np.concatenate([[0.0], tps / max(yt.sum(), 1)])
    fpr = np.concatenate([[0.0], fps / max(len(yt) - yt.sum(), 1)])
    roc_auc = _trapz(tpr, fpr)

    cats = df_gt["gt_category"].values
    return {
        "threshold": thr,
        "accuracy": round(acc, 2),
        "balanced_accuracy": round(bal_acc, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1_score": round(f1, 2),
        "specificity": round(spec, 2),
        "mcc": round(float(mcc), 4),
        "roc_auc": round(roc_auc, 4),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "pothole_tp": int(((cats == "pth") & (y_pred == 1)).sum()),
        "normal_tn": int(((cats == "normal") & (y_pred == 0)).sum()),
        "crack_tn": int(((cats == "crack") & (y_pred == 0)).sum()),
        "shadow_tn": int(((cats == "shadow") & (y_pred == 0)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate K1 and K4 checkpoints on the 500-image external dataset.")
    parser.add_argument("--k1-ckpt", type=str, required=True, help="Path to K1 checkpoint (.pth).")
    parser.add_argument("--k4-ckpt", type=str, required=True, help="Path to K4 checkpoint (.pth).")
    parser.add_argument("--img-scale", type=int, default=800)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "External Evaluation"))
    args = parser.parse_args()

    from mmdet.apis import inference_detector

    os.makedirs(args.output_dir, exist_ok=True)
    ext_root = PROJECT_ROOT / "Data" / "External Dataset"
    img_dir = ext_root / "Images"
    csv_path = ext_root / "External Labels.csv"

    df_gt = pd.read_csv(csv_path, header=None, names=["filename", "gt_category"])
    df_gt["filename"] = df_gt["filename"].astype(str).str.strip()
    df_gt["gt_category"] = df_gt["gt_category"].astype(str).str.strip().str.lower()
    df_gt["gt_binary"] = np.where(df_gt["gt_category"] == "pth", "pothole", "normal")

    score_table = df_gt.copy()
    metric_rows = []

    for model_id, ckpt in [("K1", args.k1_ckpt), ("K4", args.k4_ckpt)]:
        t0 = time.time()
        model = build_detector(model_id, ckpt, img_scale=args.img_scale)
        scores = []
        for _, row in tqdm(df_gt.iterrows(), total=len(df_gt), desc=model_id):
            res = inference_detector(model, str(img_dir / row["filename"]))
            sc = res.pred_instances.scores.detach().cpu().numpy() if len(res.pred_instances) > 0 else np.array([])
            scores.append(float(sc.max()) if len(sc) > 0 else 0.0)
        elapsed = time.time() - t0

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scores = np.array(scores)
        score_table[f"{model_id}_score"] = scores

        for thr in [0.50, 0.60, 0.70, 0.80]:
            m = compute_metrics(df_gt, scores, thr)
            m["model"] = model_id
            m["time_s"] = round(elapsed, 1)
            metric_rows.append(m)

    score_table.to_csv(os.path.join(args.output_dir, "External Predictions.csv"), index=False)
    mdf = pd.DataFrame(metric_rows)
    mdf.to_csv(os.path.join(args.output_dir, "Threshold Sensitivity.csv"), index=False)
    print(mdf[["model", "threshold", "accuracy", "precision", "recall", "f1_score", "specificity", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
