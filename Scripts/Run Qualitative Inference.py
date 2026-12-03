import os
import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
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


def blur_license_plate(img_bgr):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    y_start, y_end = int(h * 0.61), int(h * 0.84)
    roi = out[y_start:y_end, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([180, 65, 255]))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for cnt in contours:
        if cv2.contourArea(cnt) < (w * h * 0.012):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > w * 0.35 and bh < h * 0.20:
            cands.append((y, cnt))
    cands.sort(key=lambda item: item[0])

    if cands:
        _, cnt = cands[0]
        hull = cv2.convexHull(cnt) + np.array([[[0, y_start]]])
        pmask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(pmask, hull, 255)
        pmask = cv2.dilate(pmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        blurred = cv2.GaussianBlur(out, (55, 55), 28)
        out[pmask == 255] = blurred[pmask == 255]
    return out


def draw_masks(img_bgr, scores, masks, thr: float = 0.80, blur_plate: bool = False):
    vis = blur_license_plate(img_bgr) if blur_plate else img_bgr.copy()
    keep = np.where(scores >= thr)[0]
    for idx in keep:
        sc = float(scores[idx])
        m = (masks[idx] > 0).astype(np.uint8)
        color = np.array([50, 60, 230], dtype=np.uint8)
        vis[m == 1] = (vis[m == 1].astype(np.float32) * 0.55 + color.astype(np.float32) * 0.45).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (60, 70, 255), thickness=2)

        ys, xs = np.where(m == 1)
        if len(xs) > 0:
            cv2.putText(
                vis,
                f"pothole {sc:.2f}",
                (int(xs.min()), max(int(ys.min()) - 8, 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return vis, len(keep)


def main():
    parser = argparse.ArgumentParser(description="Run qualitative pothole segmentation inference on input images.")
    parser.add_argument("--model", type=str, default="K4", choices=["K1", "K4"])
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (.pth).")
    parser.add_argument("--images", nargs="+", required=True, help="Input image paths.")
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--img-scale", type=int, default=800)
    parser.add_argument("--blur-plate", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "Qualitative Inference"))
    args = parser.parse_args()

    _patch_torch_load()
    _load("Core/Custom Modules.py", "custom_modules")
    base_cfg = _load("Core/Base Config.py", "base_config")
    model_defs = _load("Core/Model Definitions.py", "model_definitions")

    from mmdet.apis import init_detector, inference_detector
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    backbone_name = "ResNet-50" if args.model == "K1" else "Swin-T"
    backbone_cfg, neck_cfg = model_defs.get_backbone_and_neck(backbone_name, "FPN", pretrained=False)

    cfg = base_cfg.build_config(backbone_cfg, neck_cfg, work_dir="/tmp/mmdet_qual", epochs=1, vis_name="qual")
    cfg.test_dataloader = dict(
        dataset=dict(
            type="CocoDataset",
            metainfo=dict(classes=("pth",)),
            pipeline=[
                dict(type="LoadImageFromFile"),
                dict(type="Resize", scale=(args.img_scale, args.img_scale), keep_ratio=True),
                dict(type="Pad", size_divisor=32),
                dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
            ],
        )
    )
    cfg.model.test_cfg.rcnn.score_thr = 0.001
    cfg.model.test_cfg.rcnn.nms = dict(type="soft_nms", iou_threshold=0.5, min_score=0.001)
    model = init_detector(cfg, args.ckpt, device="cuda:0" if torch.cuda.is_available() else "cpu")
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    for img_path in args.images:
        img_bgr = cv2.imread(img_path)
        res = inference_detector(model, img_path)
        inst = res.pred_instances
        scores = inst.scores.detach().cpu().numpy() if len(inst) > 0 else np.array([])
        masks = inst.masks.detach().cpu().numpy() if len(inst) > 0 else np.zeros((0, img_bgr.shape[0], img_bgr.shape[1]), dtype=bool)
        vis, n_det = draw_masks(img_bgr, scores, masks, thr=args.threshold, blur_plate=args.blur_plate)
        out_path = os.path.join(args.output_dir, f"{Path(img_path).stem} Result.png")
        cv2.imwrite(out_path, vis)
        print(f"{img_path} -> {n_det} detections -> {out_path}")


if __name__ == "__main__":
    main()
