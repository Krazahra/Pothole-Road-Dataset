import os
import gc
import glob
import time
import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import torch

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


def main():
    parser = argparse.ArgumentParser(description="Parameter-control ablation: ResNet-101 + FPN vs Swin-T + FPN.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "Parameter Control Ablation"))
    args = parser.parse_args()

    _patch_torch_load()
    _load("Core/Custom Modules.py", "custom_modules")
    base_cfg = _load("Core/Base Config.py", "base_config")
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    from mmdet.utils import register_all_modules
    from mmengine.runner import Runner

    register_all_modules(init_default_scope=True)

    work_dir = os.path.join(args.output_dir, f"K1 R101 Seed {args.seed}")
    os.makedirs(work_dir, exist_ok=True)

    backbone_cfg, neck_cfg = model_defs.get_backbone_and_neck("ResNet-101", "FPN", pretrained=False)
    cfg = base_cfg.build_config(
        backbone_cfg=backbone_cfg,
        neck_cfg=neck_cfg,
        work_dir=work_dir,
        epochs=args.epochs,
        vis_name=f"ablation_r101_s{args.seed}",
    )

    cfg.load_from = model_defs.COCO_PRETRAINED_URLS["K1-R101"]
    cfg.train_dataloader.batch_size = 2
    cfg.train_dataloader.dataset.pipeline = base_cfg.get_boosted_train_pipeline(640, 896)
    cfg.val_dataloader.dataset.pipeline = base_cfg.get_val_pipeline(800)
    cfg.model.test_cfg.rcnn.score_thr = 0.001
    cfg.model.test_cfg.rcnn.nms = dict(type="soft_nms", iou_threshold=0.5, min_score=0.001)
    cfg.optim_wrapper = dict(
        type="AmpOptimWrapper",
        loss_scale="dynamic",
        accumulative_counts=2,
        optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
        clip_grad=dict(max_norm=10.0, norm_type=2),
    )
    cfg.custom_hooks = [
        dict(type="EMAHook", ema_type="ExpMomentumEMA", momentum=0.0002, update_buffers=True, priority=49)
    ]
    cfg.randomness = dict(seed=args.seed, deterministic=False)

    t0 = time.time()
    runner = Runner.from_cfg(cfg)
    runner.train()
    train_min = (time.time() - t0) / 60.0

    best_val = base_cfg.read_best_val_metrics(work_dir)
    best_ckpts = sorted(glob.glob(os.path.join(work_dir, "best_coco_segm_mAP_50_*.pth")))
    best_ckpt = best_ckpts[-1] if best_ckpts else os.path.join(work_dir, f"epoch_{args.epochs}.pth")

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    data_root = base_cfg.INTERNAL_DATA_ROOT
    cfg.test_dataloader = dict(
        batch_size=1,
        num_workers=2,
        persistent_workers=False,
        drop_last=False,
        sampler=dict(type="DefaultSampler", shuffle=False),
        dataset=dict(
            type="CocoDataset",
            data_root=data_root,
            ann_file="Test/Annotations.coco.json",
            data_prefix=dict(img="Test"),
            metainfo=dict(classes=("pth",)),
            test_mode=True,
            pipeline=base_cfg.get_val_pipeline(800),
        ),
    )
    cfg.test_cfg = dict(type="TestLoop")
    cfg.test_evaluator = dict(
        type="CocoMetric",
        ann_file=os.path.join(data_root, "Test", "Annotations.coco.json"),
        metric=["bbox", "segm"],
    )
    cfg.load_from = best_ckpt
    cfg.train_dataloader = cfg.train_cfg = cfg.optim_wrapper = cfg.param_scheduler = None
    cfg.val_dataloader = cfg.val_cfg = cfg.val_evaluator = None
    cfg.custom_hooks = []

    test_metrics = Runner.from_cfg(cfg).test()
    row = {
        "model": "K1-R101",
        "backbone": "ResNet-101",
        "neck": "FPN",
        "params_M": 63.0,
        "seed": args.seed,
        "train_min": round(train_min, 1),
        "val_segm_50": round(float(best_val.get("coco/segm_mAP_50", 0.0)), 4),
        "val_segm_5095": round(float(best_val.get("coco/segm_mAP", 0.0)), 4),
        "test_bbox_50": round(float(test_metrics.get("coco/bbox_mAP_50", 0.0)), 4),
        "test_segm_50": round(float(test_metrics.get("coco/segm_mAP_50", 0.0)), 4),
        "test_segm_5095": round(float(test_metrics.get("coco/segm_mAP", 0.0)), 4),
    }
    pd.DataFrame([row]).to_csv(os.path.join(args.output_dir, "Parameter Control Summary.csv"), index=False)
    print(row)


if __name__ == "__main__":
    main()
