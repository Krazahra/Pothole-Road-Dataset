import argparse
import numpy as np
import pandas as pd
from scipy import stats


def analyze(csv_path: str):
    df = pd.read_csv(csv_path)
    model_col = "model" if "model" in df.columns else "id"
    k1 = df[df[model_col] == "K1"].sort_values("seed")
    k4 = df[df[model_col] == "K4"].sort_values("seed")

    metrics = [
        ("val_segm_50", "Val Mask mAP@0.5"),
        ("val_segm_5095", "Val Mask mAP@0.5:0.95"),
        ("test_bbox_50", "Test BBox mAP@0.5"),
        ("test_segm_50", "Test Mask mAP@0.5"),
        ("test_segm_5095", "Test Mask mAP@0.5:0.95"),
    ]

    rows = []
    for col, label in metrics:
        if col not in df.columns:
            continue
        v1 = k1[col].values.astype(float)
        v4 = k4[col].values.astype(float)
        diff = v4 - v1

        _, p_sw = stats.shapiro(diff)
        t_stat, p_val = stats.ttest_rel(v4, v1)
        mean_diff = float(np.mean(diff))
        se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
        ci_low, ci_high = stats.t.interval(0.95, len(diff) - 1, loc=mean_diff, scale=se)

        rows.append(
            {
                "Metric": label,
                "K1 Mean": round(float(np.mean(v1)), 4),
                "K1 Std": round(float(np.std(v1, ddof=1)), 4),
                "K4 Mean": round(float(np.mean(v4)), 4),
                "K4 Std": round(float(np.std(v4, ddof=1)), 4),
                "Mean Diff (K4 - K1)": round(mean_diff, 4),
                "CI 95 Low": round(float(ci_low), 4),
                "CI 95 High": round(float(ci_high), 4),
                "Shapiro p": round(float(p_sw), 4),
                "t stat": round(float(t_stat), 3),
                "Paired t p": round(float(p_val), 6),
            }
        )

    res_df = pd.DataFrame(rows)
    print(res_df.to_string(index=False))
    return res_df


def main():
    parser = argparse.ArgumentParser(description="Run Shapiro-Wilk and two-tailed paired t-test on 5-seed results.")
    parser.add_argument("--summary-csv", type=str, required=True, help="Path to 5-seed summary CSV.")
    parser.add_argument("--output-csv", type=str, default="", help="Optional output CSV path.")
    args = parser.parse_args()

    res_df = analyze(args.summary_csv)
    if args.output_csv:
        res_df.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
