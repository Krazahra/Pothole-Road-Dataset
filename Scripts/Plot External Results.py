import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def compute_roc(y_true, y_score):
    order = np.argsort(-y_score)
    yt = y_true[order]
    tps = np.cumsum(yt)
    fps = np.cumsum(1 - yt)
    tpr = np.concatenate([[0.0], tps / max(yt.sum(), 1)])
    fpr = np.concatenate([[0.0], fps / max(len(yt) - yt.sum(), 1)])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def get_cm(df, scores, thr):
    y_true = (df["gt_binary"].values == "pothole").astype(int)
    y_pred = (scores >= thr).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def draw_cm(ax, cm, title, vmax):
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    labels = ["Normal", "Pothole"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontweight="normal")
    ax.set_yticklabels(labels, fontweight="normal")
    ax.set_xlabel("Predicted Label", fontweight="normal")
    ax.set_ylabel("True Label", fontweight="normal")
    ax.set_title(title, fontsize=13, fontweight="normal", pad=10)

    thresh = vmax * 0.55
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            color = "white" if val > thresh else "#1a1a1a"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=14, fontweight="normal")
    return im


def main():
    parser = argparse.ArgumentParser(description="Plot confusion matrices and ROC curves from external predictions.")
    parser.add_argument(
        "--predictions-csv",
        type=str,
        default=str(PROJECT_ROOT / "Outputs" / "External Evaluation" / "External Predictions.csv"),
    )
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "Outputs" / "External Evaluation"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.predictions_csv)
    y_true = (df["gt_binary"].values == "pothole").astype(int)
    s1 = df["K1_score"].values
    s4 = df["K4_score"].values

    cm1 = get_cm(df, s1, args.threshold)
    cm4 = get_cm(df, s4, args.threshold)
    vmax = max(int(cm1.max()), int(cm4.max()))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    im1 = draw_cm(axes[0], cm1, "K1", vmax)
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    im4 = draw_cm(axes[1], cm4, "K4", vmax)
    fig.colorbar(im4, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout(w_pad=3.0)
    cm_path = os.path.join(args.output_dir, "Confusion Matrices.png")
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fpr1, tpr1, auc1 = compute_roc(y_true, s1)
    fpr4, tpr4, auc4 = compute_roc(y_true, s4)
    fig2, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot(fpr1, tpr1, color="#1f77b4", lw=2.0, label=f"K1 (AUC = {auc1:.4f})")
    ax.plot(fpr4, tpr4, color="#d62728", lw=2.2, label=f"K4 (AUC = {auc4:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", lw=1.0, ls="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (External Evaluation)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(args.output_dir, "ROC Curve.png")
    fig2.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"Saved figures to {cm_path} and {roc_path}")


if __name__ == "__main__":
    main()
