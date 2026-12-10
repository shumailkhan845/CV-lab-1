# Lab 02 — Effect of Image Filtering on Skin-Lesion Classification

## Overview

This lab investigates how different spatial-domain image-processing filters affect skin-lesion classification using pretrained deep-learning models.

The experiment uses the **HAM10000** skin-lesion dataset and compares the performance of three pretrained CNN architectures under different image-filtering conditions.

The purpose is to determine whether preprocessing an image with classical spatial filters changes the ability of pretrained deep-learning models to classify skin lesions.

---

## Objective

The main objectives of this lab are:

* Evaluate pretrained CNN models on original, unfiltered images.
* Apply different spatial-domain image filters to the same dataset.
* Compare model performance before and after filtering.
* Analyze the effect of smoothing, sharpening, and edge detection.
* Compare Accuracy, Precision, Recall, F1-score, Macro-F1, Balanced Accuracy, and AUC.
* Investigate which lesion classes are most affected by image filtering.

---

## Dataset

The experiments use the **HAM10000 (Human Against Machine with 10000 training images)** dataset.

The dataset contains seven skin-lesion classes:

| Code  | Class                                           |
| ----- | ----------------------------------------------- |
| akiec | Actinic keratoses and intraepithelial carcinoma |
| bcc   | Basal cell carcinoma                            |
| bkl   | Benign keratosis-like lesions                   |
| df    | Dermatofibroma                                  |
| mel   | Melanoma                                        |
| nv    | Melanocytic nevi                                |
| vasc  | Vascular lesions                                |

The dataset is divided into training, validation, and testing sets using a stratified split so that the class distribution is maintained across the splits.

---

## Models

The three pretrained models were selected from the results obtained in Lab Activity 1.

| Model           | Lab 1 Accuracy |
| --------------- | -------------: |
| EfficientNet-B0 |         64.41% |
| ResNet50        |         61.02% |
| ResNet18        |         58.47% |

These models are used in Lab 02 to investigate whether image filtering affects different CNN architectures in the same way.

---

## Image Filters

Each model is evaluated using the original images and five spatial-domain filters.

### 1. No Filter

The original image is used without additional spatial filtering.

This acts as the baseline for comparison.

### 2. Average Filter

A mean filter is applied using a local neighborhood.

It smooths the image and reduces small variations and noise.

### 3. Gaussian Filter

Gaussian smoothing is applied to reduce high-frequency information while producing a smoother image.

### 4. Median Filter

A median filter replaces each pixel with the median value of its neighborhood.

It is commonly useful for reducing noise while preserving edges better than simple averaging.

### 5. Sharpening Filter

A sharpening kernel is applied to enhance high-frequency details and boundaries.

This may make lesion structures and edges more prominent.

### 6. Sobel Edge Filter

The Sobel operator is used to detect image edges.

The resulting image emphasizes boundaries and structural information rather than the original color and texture information.

---

## Experimental Design

Each model is evaluated under six input conditions:

```text
3 Models × 6 Filters = 18 Experiments
```

The experimental combinations are:

```text
EfficientNet-B0
    ├── No Filter
    ├── Average
    ├── Gaussian
    ├── Median
    ├── Sharpening
    └── Sobel

ResNet50
    ├── No Filter
    ├── Average
    ├── Gaussian
    ├── Median
    ├── Sharpening
    └── Sobel

ResNet18
    ├── No Filter
    ├── Average
    ├── Gaussian
    ├── Median
    ├── Sharpening
    ├── Sobel
```

The same dataset split and evaluation metrics are used across the experiments.

---

## Evaluation Metrics

The following metrics are recorded:

* Accuracy
* Precision
* Recall
* F1-score
* Macro-F1
* Balanced Accuracy
* AUC

Macro-F1 and Balanced Accuracy are particularly important because HAM10000 contains significant class imbalance.

---

## Experimental Status

**Status: In Progress**

The complete set of experiments has **not yet been completed**.

The current notebook contains the experimental pipeline for running the model/filter combinations, but final results have not yet been generated for all 18 experiments.

Therefore, final conclusions about which filter performs best are intentionally not reported at this stage.

---

## Expected Results

After completing the experiments, the results will be organized in a table similar to:

| Model           | Filter   | Accuracy | Precision | Recall | F1-score | Macro-F1 | Balanced Accuracy | AUC |
| --------------- | -------- | -------: | --------: | -----: | -------: | -------: | ----------------: | --: |
| EfficientNet-B0 | None     |        — |         — |      — |        — |        — |                 — |   — |
| EfficientNet-B0 | Average  |        — |         — |      — |        — |        — |                 — |   — |
| EfficientNet-B0 | Gaussian |        — |         — |      — |        — |        — |                 — |   — |
| EfficientNet-B0 | Median   |        — |         — |      — |        — |        — |                 — |   — |
| EfficientNet-B0 | Sharpen  |        — |         — |      — |        — |        — |                 — |   — |
| EfficientNet-B0 | Sobel    |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | None     |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | Average  |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | Gaussian |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | Median   |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | Sharpen  |        — |         — |      — |        — |        — |                 — |   — |
| ResNet50        | Sobel    |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | None     |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | Average  |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | Gaussian |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | Median   |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | Sharpen  |        — |         — |      — |        — |        — |                 — |   — |
| ResNet18        | Sobel    |        — |         — |      — |        — |        — |                 — |   — |

---

## Planned Analysis

Once all experiments are complete, the following analyses will be performed:

1. Compare each filtered condition with the unfiltered baseline.
2. Measure changes in Accuracy, Macro-F1, and Balanced Accuracy.
3. Determine whether filtering affects all three models consistently.
4. Identify the filter producing the largest performance change.
5. Analyze per-class precision, recall, and F1-score.
6. Generate confusion matrices.
7. Plot training and validation accuracy.
8. Plot training and validation loss.
9. Compare ROC-AUC values where applicable.
10. Explain how classical image filtering interacts with CNN feature extraction.

---

## Implementation

The project is implemented in Python using:

* PyTorch
* Torchvision
* OpenCV
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* Seaborn
* KaggleHub

The experiments are designed to run in Google Colab/Jupyter Notebook with GPU acceleration.

---

This lab examines the relationship between classical spatial-domain image processing and modern deep-learning-based image classification.

Instead of assuming that filtering improves classification, the experiments are designed to measure its actual effect on pretrained CNN models using the same dataset and evaluation procedure.

**Experimental status: In Progress**
