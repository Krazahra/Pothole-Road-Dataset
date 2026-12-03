import os
import json
import glob
from pathlib import Path
from mmengine.config import Config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERNAL_DATA_ROOT = str(PROJECT_ROOT / "Data" / "Internal Dataset")

DEFAULT_CFG = {
    "data_root": INTERNAL_DATA_ROOT,
    "train_ann": "Train/Annotations.coco.json",
    "train_img": "Train",
    "val_ann": "Valid/Annotations.coco.json",
    "val_img": "Valid",
    "test_ann": "Test/Annotations.coco.json",
    "test_img": "Test",
    "batch_size": 4,
    "num_workers": 2,
    "input_size": 640,
}


def get_train_pipeline(size: int = 640):
    return [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(type="RandomFlip", prob=0.5),
        dict(type="RandomResize", scale=[(480, 480), (size, size)], keep_ratio=True),
        dict(type="Pad", size_divisor=32),
        dict(type="PackDetInputs"),
    ]


def get_boosted_train_pipeline(min_size: int = 640, max_size: int = 896):
    return [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(
            type="PhotoMetricDistortion",
            brightness_delta=24,
            contrast_range=(0.75, 1.25),
            saturation_range=(0.75, 1.25),
            hue_delta=12,
        ),
        dict(type="RandomFlip", prob=0.5),
        dict(type="RandomResize", scale=[(min_size, min_size), (max_size, max_size)], keep_ratio=True),
        dict(type="Pad", size_divisor=32),
        dict(type="PackDetInputs"),
    ]


def get_val_pipeline(size: int = 800):
    return [
        dict(type="LoadImageFromFile"),
        dict(type="Resize", scale=(size, size), keep_ratio=True),
        dict(type="Pad", size_divisor=32),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(type="PackDetInputs"),
    ]


def get_rpn_head():
    return dict(
        type="RPNHead",
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(type="AnchorGenerator", scales=[8], ratios=[0.5, 1.0, 2.0], strides=[4, 8, 16, 32]),
        bbox_coder=dict(type="DeltaXYWHBBoxCoder", target_means=[0.0, 0.0, 0.0, 0.0], target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type="L1Loss", loss_weight=1.0),
    )


def get_roi_head():
    return dict(
        type="StandardRoIHead",
        bbox_roi_extractor=dict(
            type="SingleRoIExtractor",
            roi_layer=dict(type="RoIAlign", output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32],
        ),
        bbox_head=dict(
            type="Shared2FCBBoxHead",
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=1,
            bbox_coder=dict(
                type="DeltaXYWHBBoxCoder",
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2],
            ),
            reg_class_agnostic=False,
            loss_cls=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
            loss_bbox=dict(type="L1Loss", loss_weight=1.0),
        ),
        mask_roi_extractor=dict(
            type="SingleRoIExtractor",
            roi_layer=dict(type="RoIAlign", output_size=14, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32],
        ),
        mask_head=dict(
            type="FCNMaskHead",
            num_convs=4,
            in_channels=256,
            conv_out_channels=256,
            num_classes=1,
            loss_mask=dict(type="CrossEntropyLoss", use_mask=True, loss_weight=1.0),
        ),
    )


def get_train_cfg():
    return dict(
        rpn=dict(
            assigner=dict(
                type="MaxIoUAssigner",
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1,
            ),
            sampler=dict(type="RandomSampler", num=256, pos_fraction=0.5, neg_pos_ub=-1, add_gt_as_proposals=False),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        rpn_proposal=dict(nms_pre=2000, max_per_img=1000, nms=dict(type="nms", iou_threshold=0.7), min_bbox_size=0),
        rcnn=dict(
            assigner=dict(
                type="MaxIoUAssigner",
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=True,
                ignore_iof_thr=-1,
            ),
            sampler=dict(type="RandomSampler", num=512, pos_fraction=0.25, neg_pos_ub=-1, add_gt_as_proposals=True),
            mask_size=28,
            pos_weight=-1,
            debug=False,
        ),
    )


def get_test_cfg():
    return dict(
        rpn=dict(nms_pre=1000, max_per_img=1000, nms=dict(type="nms", iou_threshold=0.7), min_bbox_size=0),
        rcnn=dict(score_thr=0.05, nms=dict(type="nms", iou_threshold=0.5), max_per_img=100, mask_thr_binary=0.5),
    )


def build_config(backbone_cfg, neck_cfg, work_dir, epochs, vis_name, data_root=None, classes=("pth",)):
    root = data_root or DEFAULT_CFG["data_root"]
    size = DEFAULT_CFG["input_size"]
    return Config(
        dict(
            model=dict(
                type="MaskRCNN",
                data_preprocessor=dict(
                    type="DetDataPreprocessor",
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    bgr_to_rgb=True,
                    pad_mask=True,
                    pad_size_divisor=32,
                ),
                backbone=backbone_cfg,
                neck=neck_cfg,
                rpn_head=get_rpn_head(),
                roi_head=get_roi_head(),
                train_cfg=get_train_cfg(),
                test_cfg=get_test_cfg(),
            ),
            train_dataloader=dict(
                batch_size=DEFAULT_CFG["batch_size"],
                num_workers=DEFAULT_CFG["num_workers"],
                persistent_workers=True,
                sampler=dict(type="DefaultSampler", shuffle=True),
                batch_sampler=dict(type="AspectRatioBatchSampler"),
                dataset=dict(
                    type="CocoDataset",
                    data_root=root,
                    ann_file=DEFAULT_CFG["train_ann"],
                    data_prefix=dict(img=DEFAULT_CFG["train_img"]),
                    metainfo=dict(classes=classes),
                    filter_cfg=dict(filter_empty_gt=False, min_size=0),
                    pipeline=get_train_pipeline(size),
                ),
            ),
            val_dataloader=dict(
                batch_size=1,
                num_workers=DEFAULT_CFG["num_workers"],
                persistent_workers=True,
                drop_last=False,
                sampler=dict(type="DefaultSampler", shuffle=False),
                dataset=dict(
                    type="CocoDataset",
                    data_root=root,
                    ann_file=DEFAULT_CFG["val_ann"],
                    data_prefix=dict(img=DEFAULT_CFG["val_img"]),
                    metainfo=dict(classes=classes),
                    filter_cfg=dict(filter_empty_gt=False, min_size=0),
                    pipeline=get_val_pipeline(size),
                ),
            ),
            val_evaluator=dict(
                type="CocoMetric",
                ann_file=os.path.join(root, DEFAULT_CFG["val_ann"]),
                metric=["bbox", "segm"],
                classwise=False,
            ),
            train_cfg=dict(type="EpochBasedTrainLoop", max_epochs=epochs, val_interval=4),
            val_cfg=dict(type="ValLoop"),
            optim_wrapper=dict(
                type="OptimWrapper",
                optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
            ),
            param_scheduler=[
                dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=200),
                dict(type="CosineAnnealingLR", by_epoch=True, begin=0, end=epochs, eta_min=1e-6),
            ],
            default_hooks=dict(
                timer=dict(type="IterTimerHook"),
                logger=dict(type="LoggerHook", interval=10),
                param_scheduler=dict(type="ParamSchedulerHook"),
                checkpoint=dict(type="CheckpointHook", interval=4, max_keep_ckpts=3, save_best="coco/segm_mAP_50", rule="greater"),
                sampler_seed=dict(type="DistSamplerSeedHook"),
                visualization=dict(type="DetVisualizationHook"),
            ),
            log_level="WARNING",
            work_dir=work_dir,
            default_scope="mmdet",
            env_cfg=dict(
                cudnn_benchmark=False,
                mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                dist_cfg=dict(backend="nccl"),
            ),
            vis_backends=[dict(type="LocalVisBackend")],
            visualizer=dict(type="DetLocalVisualizer", vis_backends=[dict(type="LocalVisBackend")], name=vis_name),
            randomness=dict(seed=42, deterministic=False),
        )
    )


def read_best_val_metrics(work_dir: str):
    best = {}
    for fpath in sorted(glob.glob(os.path.join(work_dir, "*/vis_data/scalars.json"))):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue
                if "coco/segm_mAP_50" in entry:
                    if not best or entry["coco/segm_mAP_50"] >= best.get("coco/segm_mAP_50", -1):
                        best = entry
    return best
