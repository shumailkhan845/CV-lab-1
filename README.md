# Skin Cancer Classification Using Deep Learning

A deep learning project for multi-class skin cancer classification using the **ISIC skin cancer dataset**. The project compares multiple pretrained CNN architectures and traditional machine-learning classifiers using deep features.

## Dataset

Dataset: **Skin Cancer ISIC - The International Skin Imaging Collaboration**

## Table 1 — CNN Model Comparison

Seven pretrained CNN architectures are fine-tuned for **5 epochs**:

* VGG16
* VGG19
* ResNet18
* ResNet50
* ResNet101
* DenseNet121
* EfficientNet-B0

Image preprocessing includes resizing to `224 × 224`, ImageNet normalization, and training-time augmentation.

Each model is evaluated using:

* Accuracy
* Macro Precision
* Macro Recall
* Macro F1-Score
* Macro ROC-AUC

The best validation checkpoint is used for final test evaluation.

## Table 2 — Traditional Classifier Comparison

For the second experiment, **ResNet50 pretrained on ImageNet** is used as a fixed deep feature extractor.

The final classification layer is removed, producing a **2048-dimensional feature vector** for each image.

These deep features are then given to seven traditional classifiers:

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors (KNN)
* Linear SVM
* RBF-SVM
* XGBoost

The classifiers are evaluated using the same metrics:

* Accuracy
* Macro Precision
* Macro Recall
* Macro F1-Score
* Macro ROC-AUC

## Evaluation

All reported metrics are calculated directly from the held-out test set. No manually assigned or fabricated performance values are used.

The experiments also generate:

* Training/validation loss curves
* Training/validation accuracy curves
* Confusion matrices
* Classification reports
* CSV result tables
* Saved CNN model weights
* Saved traditional classifiers
* Extracted ResNet50 feature arrays

The final numerical results are generated automatically after execution.

### Table 1

| Model           | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | AUC (%) |
| --------------- | -----------: | ------------: | ---------: | -----------: | ------: |
| AlexNet         |        36.84 |         27.78 |      24.81 |        22.96 |     N/A |
| VGG16           |        54.24 |         50.77 |      53.47 |        48.37 |   90.29 |
| VGG19           |        49.15 |         47.17 |      49.31 |        42.68 |   89.10 |
| ResNet18        |        58.47 |         59.96 |      56.94 |        55.04 |   92.48 |
| ResNet50        |        61.02 |         59.53 |      59.03 |        56.48 |   90.83 |
| ResNet101       |        56.78 |         57.14 |      55.56 |        50.26 |   93.89 |
| DenseNet121     |        56.78 |         57.14 |      55.56 |        50.26 |   93.89 |
| EfficientNet-B0 |        52.41 |         62.64 |      61.81 |        60.54 |     N/A |

### Table 2

| Feature Extractor | Classifier                | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| ----------------- | ------------------------- | -----------: | ------------: | ---------: | -----------: |
| Deep Features     | Logistic Regression       |        44.92 |         47.64 |      45.83 |        44.15 |
| Deep Features     | Decision Tree             |        26.27 |         25.10 |      27.55 |        23.15 |
| Deep Features     | Random Forest             |        38.14 |         23.31 |      40.28 |        28.61 |
| Deep Features     | K-Nearest Neighbors (KNN) |        33.90 |         37.98 |      33.80 |        31.07 |
| Deep Features     | Linear SVM                |        46.00 |         50.00 |      47.00 |        45.00 |
| Deep Features     | RBF-SVM                   |        38.00 |         52.00 |      37.00 |        35.00 |
| Deep Features     | XGBoost                   |        45.00 |         58.00 |      46.00 |        43.00 |



### Table 3
| Model           | Parameters (M) | Model Size (MB) | FLOPs (G) | Inference Time (ms) | Accuracy (%) |
| --------------- | -------------: | --------------: | --------: | ------------------: | -----------: |
| AlexNet         |          57.04 |          217.60 |      1.42 |                1.94 |        49.15 |
| VGG16           |         134.30 |          512.32 |     30.93 |                9.48 |        50.00 |
| VGG19           |         139.61 |          532.57 |     39.26 |               11.42 |        38.14 |
| ResNet18        |          11.18 |           42.73 |      3.65 |                2.63 |        50.00 |
| ResNet50        |          23.53 |           90.05 |      8.26 |                8.33 |        61.02 |
| DenseNet121     |              — |               — |         — |                   — |            — |
| EfficientNet-B0 |              — |               — |         — |                   — |            — |



