---
title: DentaScan AI
emoji: 🦷
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---
# Dental Radiograph Pathology Identifier

Detects **Impacted teeth, Caries, Periapical Lesions and Deep Caries** in panoramic dental X-rays using YOLOv8, and tests whether adding a **CBAM attention module** improves detection. Includes a web app (DentaScan AI) that shows both models side by side.

## Live demo
Coming soon.

## Results (validation set, 141 images)

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| YOLOv8n (baseline) | 0.512 | 0.528 | 0.498 | 0.318 |
| YOLOv8n + CBAM | 0.444 | 0.504 | 0.442 | 0.276 |

Both models used identical data, split, epochs (50), image size (640), batch size (16) and seed (42).

**Finding:** CBAM did not improve detection on this small, imbalanced dataset.

A teammate repeated the experiment with YOLO11s (about 85 epochs, early stopped) and reached the same trend: mAP@50 went from 0.555 to 0.548 with CBAM.

### Training curves and confusion matrices

| Baseline | CBAM |
|---|---|
| ![](runs/detect/runs/baseline/results.png) | ![](runs/detect/runs/cbam/results.png) |
| ![](runs/detect/runs/baseline/confusion_matrix_normalized.png) | ![](runs/detect/runs/cbam/confusion_matrix_normalized.png) |

## Dataset
[DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) (MICCAI 2023), fully annotated subset: 705 panoramic X-rays, split 564 train / 141 validation. The dataset is not included in this repository (non-commercial licence).

## Method
- Annotations converted from COCO to YOLO format
- Baseline: pretrained YOLOv8n
- Proposed: YOLOv8n with one CBAM block after SPPF (+8,290 parameters)
- Metrics: precision, recall, mAP@50, mAP@50-95

## Project structure
- `convert_data.py` - COCO to YOLO conversion and train/val split
- `train_baseline.py`, `train_cbam.py` - training scripts
- `app.py`, `static/index.html` - FastAPI back end and web interface
- `runs/` - trained weights, curves and confusion matrices
- `samples/` - sample X-rays for the demo

## Limitations
Small dataset, strong class imbalance (only 30 Periapical Lesion objects in validation), one run per model, no clinical validation.

## Disclaimer
Research prototype only. Not for medical diagnosis.