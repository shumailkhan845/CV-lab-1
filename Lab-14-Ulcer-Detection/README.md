# Multi-Scale Ulcer Localization and Detection Under Specular Reflections

Computer Vision — Final Lab Assessment. An end-to-end ulcer **object detection** benchmark comparing three paradigms:

1. **Classical ML**: multi-scale sliding window + HOG / LBP / colour histogram + Linear SVM
2. **Deep CNN**: YOLO11-n (FPN/PAN neck, Mosaic + Copy-Paste)
3. **Vision Transformer**: RT-DETR-L (object queries, Hungarian matching, no NMS)

## Files
| File | Purpose |
|---|---|
| `Ulcer_Detection_Final_Lab_Colab.ipynb` | Main notebook (Google Colab ready) |
| `ulcer_detection_lab.py` | Same code as a plain Python script |
| `CV_lab_14.ipynb` | Earlier working copy of the lab |

## Quick start (Google Colab)
1. Upload the notebook to Colab.
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all** (≈45–60 min on a T4, mostly RT-DETR training)

The first cell installs `ultralytics` and `tabulate`. Everything else is preinstalled on Colab.

## Dataset
Set `DATA_SOURCE` in the config cell:

| Value | Meaning |
|---|---|
| `"synthetic"` (default) | Generates a 300/60/60 synthetic endoscopy dataset with the 3 traps built in: ~25 % tiny lesions (< 32×32 px), specular glare, clustered / overlapping ulcers |
| `"drive"` | Your YOLO-format dataset in Google Drive (`DRIVE_DATASET` path) |
| `"zip"` | Same layout as a `.zip` (`ZIP_PATH`) |

Expected layout: `images/{train,val,test}` + `labels/{train,val,test}` (YOLO box or polygon labels; all classes are treated as "ulcer").

## What the notebook does
| Section | Content |
|---|---|
| Utilities | IoU, GIoU and greedy NMS (checked against torchvision); COCO-style evaluator (mAP@0.5, mAP@0.5:0.95, AP small/medium/large); HSV specular-glare detector; FP taxonomy (glare / localisation / background) |
| **Stage 1** | HOG + LBP + HSV histogram → SVM, image pyramid sized from GT box sizes, greedy NMS. Counts **glare-induced FPs** and shows precision **before vs. after one round of Hard-Negative Mining** |
| **Stage 2** | YOLO11-n with Mosaic + Copy-Paste; train/val box (CIoU/DFL) and cls loss curves; **AP<sub>small</sub> vs AP<sub>large</sub>** |
| **Stage 3** | RT-DETR-L fine-tuning; convergence and box-regression stability vs. YOLO; clustered-lesion recall vs. NMS threshold |
| Qualitative | Side-by-side figure (GT, classical, YOLO, RT-DETR) on clustered and heavy-glare test images |
| **Stage 4** | B1, B2, B<sub>gt</sub> from a test image; step-by-step IoU, GIoU and NMS (τ = 0.5) derivation, verified with torchvision |
| Benchmark | Fills the assessment table: mAP@0.50, mAP@0.50:0.95, AP<sub>small</sub>, FP/image, FPS |
| Analysis | Written answers: Q1 NMS vs. Hungarian matching, Q2 image pyramid vs. FPN, Q3 clinical FP/FN trade-off |

Operating thresholds for FP/image are chosen per model by **max F1 on the validation split**.

## Outputs (`/content/outputs`)
- `00_dataset_samples.png`, `01_hard_negative_mining.png`, `02_training_curves.png`, `03_convergence.png`, `04_qualitative_comparison.png`, `05_stage4_boxes.png`
- `benchmark_table.csv` / `.md`, `results.json`
- `runs/yolo`, `runs/rtdetr`: trained weights and Ultralytics logs

Set `SAVE_TO_DRIVE = True` to copy everything to `DRIVE_OUT` in Google Drive.

## Notes
- Trained weights are cached. Re-running skips training unless `RETRAIN = True`.
- No GPU → the notebook falls back to a small CPU budget (slow, lower accuracy).
- For the handwritten Stage 4 part, copy the printed coordinates onto paper and compare with the rendered derivation.
