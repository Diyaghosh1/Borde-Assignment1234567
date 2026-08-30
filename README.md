# Borde Assignment Submission

## Task 1 — Bash Script
GitHub Repository: https://github.com/Diyaghosh1/Borde-Assignment1234567
File: `Task_1_Bash/solution.sh`

The script reads the provided file `1` and prints each line of its contents.

## Task 2 — YOLOv5

Model: YOLOv5s

Dataset: 24-class pistachio object detection dataset

Training:
- Image size: 640
- Epochs: 3
- Training images: 14,707
- Validation images: 5,000
- Device: CPU

Final validation metrics:
- Precision: 0.353
- Recall: 0.593
- mAP@0.5: 0.402
- mAP@0.5:0.95: 0.305

Files included:
- best.pt
- results.csv
- results.png
- confusion_matrix.png
- P_curve.png
- R_curve.png
- PR_curve.png
- F1_curve.png

## Task 3 — Segment Anything Model

Model: Meta Segment Anything Model (SAM) — ViT-B

Input: `00000000.jpg`

The Python script automatically generates segmentation masks and extracts individual segmented objects as transparent PNG crops.

Total objects/crops generated: 27

Script: `Task_3_SAM/sam_segment.py`

Output: `Task_3_SAM/cropped_objects/`

## Environment

Python 3.14.4  
PyTorch 2.13.0
