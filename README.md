# Pothole Instance Segmentation with Mask R-CNN

Official code and dataset repository for the manuscript:
**"A Systematic Comparison of Backbone-Neck Combinations in Mask R-CNN for Pothole Instance Segmentation: Internal Performance and External Robustness Analysis"**

## Repository Structure

```text
Publish Code/
├── Core/
│   ├── Module Loader.py
│   ├── Custom Modules.py
│   ├── Base Config.py
│   └── Model Definitions.py
├── Scripts/
│   ├── Run Pilot Experiment.py
│   ├── Run Full Training.py
│   ├── Run Parameter Control Ablation.py
│   ├── Run Batch Size Sensitivity.py
│   ├── Benchmark Inference Efficiency.py
│   ├── Statistical Analysis.py
│   ├── Run External Evaluation.py
│   ├── Plot External Results.py
│   └── Run Qualitative Inference.py
├── Data/
│   ├── Pilot Dataset/          (199 images: Train 149, Valid 30, Test 20)
│   ├── Internal Dataset/       (2,210 images: Train 1,547, Valid 442, Test 221)
│   └── External Dataset/       (500 field-survey images + labels + GPS metadata)
├── Requirements.txt
└── README.md
```

## Environment Setup

Recommended environment: Python 3.10, PyTorch with CUDA, and MMDetection 3.x.

```bash
conda create -n pothole_seg python=3.10 -y
conda activate pothole_seg
pip install -r Requirements.txt
mim install mmengine "mmcv>=2.0.0" "mmdet>=3.0.0"
```

## Running the Experiments

Run all commands from the root directory (`Publish Code`).

### 1. Pilot Experiment (30 Epochs, K1-K9 Rank Stability)
```bash
python "Scripts/Run Pilot Experiment.py" --epochs 30 --val-interval 5 --seed 42
```

### 2. Full 5-Seed Training (K1 and K4)
```bash
python "Scripts/Run Full Training.py" --models K1 K4 --seeds 42 123 2025 3407 5678 --epochs 40
```

### 3. Statistical Significance Analysis (Shapiro-Wilk and Paired t-test)
```bash
python "Scripts/Statistical Analysis.py" --summary-csv "Outputs/Full Training/Full Training Summary.csv"
```

### 4. Ablation Study: Parameter Control (ResNet-101 + FPN)
```bash
python "Scripts/Run Parameter Control Ablation.py" --epochs 40 --seed 42
```

### 5. Batch Size Sensitivity Analysis (Effective BS 4, 8, 16)
```bash
python "Scripts/Run Batch Size Sensitivity.py" --epochs 24 --seed 42
```

### 6. Computational Complexity and Inference Efficiency Benchmark
```bash
python "Scripts/Benchmark Inference Efficiency.py" --img-size 640
python "Scripts/Benchmark Inference Efficiency.py" --img-size 800
```

### 7. External Robustness Evaluation (500 Unseen Images)
```bash
python "Scripts/Run External Evaluation.py" \
  --k1-ckpt "Outputs/Full Training/K1/Seed 3407/best_coco_segm_mAP_50_epoch_24.pth" \
  --k4-ckpt "Outputs/Full Training/K4/Seed 3407/best_coco_segm_mAP_50_epoch_16.pth" \
  --img-scale 800
```

### 8. Plot Confusion Matrices and ROC Curve
```bash
python "Scripts/Plot External Results.py" --threshold 0.80
```

### 9. Qualitative Segmentation Inference
```bash
python "Scripts/Run Qualitative Inference.py" \
  --model K4 \
  --ckpt "Outputs/Full Training/K4/Seed 3407/best_coco_segm_mAP_50_epoch_16.pth" \
  --images "Data/External Dataset/Images/0001.jpg" \
  --threshold 0.80 \
  --blur-plate
```
