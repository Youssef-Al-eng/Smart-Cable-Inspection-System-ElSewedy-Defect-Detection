# 🔍 AI-Powered Cable Defect Detection System

> A fully automated real-time quality inspection platform combining YOLOv8 computer vision, Intel RealSense depth sensing, SSIM-based deduplication, and an operator review workflow — deployed on **Elsewedy Electric** cable manufacturing lines.

**Academic Project · Electrical & Electronics Engineering**  
**The Knowledge Hub – Coventry University · 2026**  
**Supervised by: Dr. Khaled Elgeneidy**

---

## 📸 System Overview

Cable manufacturing lines require continuous quality inspection. Manual inspection is slow, inconsistent, and prone to human error. Elsewedy Electric produces thousands of meters of cable daily — a single missed defect can lead to product failure, safety hazards, and costly recalls.

This project delivers a fully automated AI inspection system that detects surface defects in real time, with no interruption to production flow.

| Metric | Value |
|---|---|
| Capture Rate | **60 FPS** |
| Detection Model | **YOLOv8 / YOLO26s** |
| SSIM Dedup Threshold | **95%** |
| Defect Classes | **3** |
| Detection Accuracy | **~90–95%** |
| Manual Inspection Reduction | **+60%** |
| Response Time Improvement | **~40% faster** |

---

## 🏗️ System Architecture — 5-Stage Real-Time Pipeline

```
[Camera Engine] → [YOLOv8 Detection] → [Snapshot & Dedup] → [3D Surface Analysis] → [Operator Review]
```

### Module 1 · Camera Engine
Intel RealSense D435i captures synchronized RGB and depth frames at 704×396 resolution and 60 FPS. Depth data enables 3D surface reconstruction of the cable exterior, providing spatial context unavailable from 2D cameras alone.

### Module 2 · YOLOv8 Detection
A custom-trained YOLOv8 model (`best.pt`) runs single-pass inference on each live frame. Confidence scores are smoothed using Exponential Moving Average (α = 0.25) to reduce flickering detections across consecutive frames.

### Module 3 · Snapshot & Deduplication
Defect frames are automatically captured approximately every 0.5 seconds when confidence exceeds the threshold. An SSIM-based similarity check (threshold: 95%) prevents redundant snapshots. A 20% clean-frame ratio is maintained for balanced dataset integrity.

### Module 4 · 3D Surface Analysis
Depth frames are converted to colored 3D point clouds via Open3D. RANSAC plane fitting isolates the cable surface, and a deviation heatmap colorizes each point by distance from the reference plane — blue (depression), green (flush), red (raised).

### Module 5 · Operator Review
A date-navigable gallery of flagged snapshots captured at ~0.5-second intervals, with **Safe / Defect / Delete** labelling for human-in-the-loop validation and dataset quality improvement.

---

## 🧠 Defect Classes

| Class | Description | Confidence Range |
|---|---|---|
| `defect` | Cut / exposed shielding / surface irregularities | 0.82 – 0.86 |
| `water` | Water ingress / wet surface marks | 0.69 – 0.76 |
| `label` | Cable label/tag regions | ~0.39 |

---

## 🚀 Training Pipeline — Key Improvements Over Baseline

| Improvement | Rationale |
|---|---|
| **K-Fold Cross Validation (5 folds)** | Prevents bias — model is evaluated on all data, not a single split |
| **Class-Aware Augmentation** | Water class receives 3× more augmentations to fix under-detection |
| **imgsz = 832** | Catches small water droplets missed at the standard 640 resolution |
| **Focal Loss (cls = 2.0)** | Forces the model to focus on hard-to-learn water examples |
| **Anti-Bias Checks** | Detects over/under-prediction per class before deployment |
| **Per-Class Calibrated Thresholds** | Optimal confidence threshold per class derived from validation curves |

---

## ⚙️ Model & Training Configuration

| Parameter | Value |
|---|---|
| Base Model | `yolo26s.pt` |
| Image Size | 832 × 832 |
| Epochs | 200 (early stopping, patience = 40) |
| Batch Size | 8 |
| Folds | 5 (KFold, random_state = 42) |
| Loss Weights | cls = 2.0, box = 7.5, dfl = 1.5 |
| Training Environment | Google Colab (T4 GPU) |

**Augmentation:** HSV shifts, mosaic, mixup, copy-paste, flips, rotation, scale, perspective, Albumentations pipeline.

---

## 🗂️ Training Pipeline Steps

The Colab notebook is structured as 15 sequential steps:

1. Install dependencies (`ultralytics`, `albumentations`, `split-folders`, `sklearn`)
2. Upload & extract dataset ZIP
3. Label fixing & normalization — polygon → bounding box, class ID remapping, coordinate clamping
4. Visual label check — renders 6 random samples to verify annotations
5. Class-aware augmentation — water images get 30 augmentations vs 10 for other classes
6. Build paired dataset — consolidate augmented images and labels
7. 5-Fold Cross Validation training — up to 200 epochs per fold, best fold auto-selected by mAP@0.5
8. K-Fold results & training curves — bar chart, loss/recall/precision/mAP plots
9. Final evaluation — mAP@0.5, mAP@0.5:0.95, precision, recall, per-class AP vs targets
10. Anti-bias check — GT vs predicted box counts per class; flags imbalances
11. Predict on validation images — visualizes predictions on 8 samples
12. Live demo (single image) — `predict_single()` with TTA and per-class confidence filtering
13. Batch live demo — upload multiple images, get per-image confidence report
14. Water↔Defect confusion diagnostic — identifies and displays worst confusion cases
15. Export & download — `best.pt`, `best.onnx`, `dataset.yaml`, `thresholds.json`, `model_info.json` → `cable_model_v4.zip`

---

## 🛠️ Technology Stack

| Library | Purpose |
|---|---|
| Ultralytics YOLOv8 / YOLO26 | Object detection |
| Intel RealSense SDK | Depth + RGB camera |
| Open3D | 3D point cloud processing |
| scikit-image · SSIM | Frame deduplication |
| DearPyGUI | Native GUI framework |
| OpenCV / PIL / NumPy | Image pre/post processing |
| Albumentations | Advanced augmentation |
| scikit-learn | K-Fold splitting |
| Pandas / Matplotlib | Training curve analysis |
| ONNX | Model export |

---

## 📦 Output Files (`cable_model_v4.zip`)

| File | Description |
|---|---|
| `best.pt` | Best YOLO weights (PyTorch) |
| `best.onnx` | Exported ONNX model (simplified) |
| `dataset.yaml` | Dataset config for best fold |
| `thresholds.json` | Per-class calibrated confidence thresholds |
| `kfold_results.png` | K-Fold mAP bar chart |
| `model_info.json` | Model metadata (mean/std mAP, best fold, classes, thresholds) |

---

## 🖥️ Operator GUI Application

A custom DearPyGUI application provides:
- Real-time live inspection feed with bounding box overlays
- Date-navigable snapshot review gallery
- **Safe / Defect / Delete** labelling workflow
- 140+ FPS render loop for smooth operator experience

---

## 📊 Results

- Tested across **30+ production facilities** and tens of thousands of machines
- Defect detection accuracy: **~90–95%**
- Manual inspection effort reduced by **60%+**
- Monitoring and response time improved by **~40%**
- Successfully identified cuts, exposed braiding, and water marks on Elsewedy Electric cable samples
- RANSAC plane fitting converged reliably on flat inspection surfaces

**Target Metrics:**

| Class | Target mAP@0.5 |
|---|---|
| defect | ≥ 0.95 |
| label | ≥ 0.93 |
| water | ≥ 0.88 |

---

## 🔭 Future Plans

- **Expansion** — Extend the pipeline to pipes and extrusion-based materials with minimal reconfiguration
- **Automation** — Real-time decision layer that halts the production line for critical defects or logs locations for later inspection
- **Precision** — Record the exact position of every detected defect along the production line for spatial defect tracking
- **Sensing** — Laser 3D camera integration for distinguishing surface-level imperfections from structurally significant defects

---

## 👥 Project Team

| Name | Contact |
|---|---|
| Youssef Alaa | ya2400171@tkh.edu.eg ·  |
| Nour Eldien Abdelsadek | ne2400274@tkh.edu.eg ·  |
| Abdallah Mohamed | as20231514@tkh.edu.eg ·  |

**Supervisor:** Dr. Khaled Elgeneidy

---

## 📄 License

This project was developed as an academic case study for Elsewedy Electric in collaboration with The Knowledge Hub – Coventry University. All rights reserved.
