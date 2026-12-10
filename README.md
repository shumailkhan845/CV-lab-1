# Computer Vision Work

All my Computer Vision lab work in one repository: one folder per lab, each with its notebook and README.
Every notebook has an **Open in Colab** badge at the top.

| Lab | Topic | Main techniques | Dataset |
|---|---|---|---|
| [Lab 01](Lab-01-Skin-Cancer-Classification) | Skin cancer classification | Fine-tuned CNNs (VGG16/19, ResNet18/50/101, DenseNet121, EfficientNet-B0) + ML classifiers on deep features | ISIC |
| [Lab 02](Lab-02-Image-Filtering-Skin-Lesion) | Effect of image filtering on skin-lesion classification | Spatial-domain filters + pretrained CNNs | HAM10000 |
| [Lab 04](Lab-04-Canny-Edge-Detection) | Edge detection on skin-lesion images | Gaussian smoothing, Canny with different thresholds | Skin-lesion images |
| [Lab 05](Lab-05-HOG-Steel-Defect-Detection) | Industrial steel-surface defect detection | HOG features, SVM, Random Forest | Steel surface defects |
| [Lab 06](Lab-06-SIFT-Landmark-Recognition) | Landmark recognition | SIFT, brute-force matching, Lowe's ratio test, homography + RANSAC | Landmark images |
| [Lab 10](Lab-10-ML-Algorithms) | Classic ML algorithms | Linear regression, decision tree, random forest, KNN, MLP, XGBoost | Toy data |
| [Lab 11](Lab-11) | (placeholder, no notebook yet) | | |
| [Lab 13](Lab-13-CNN-vs-ViT-CIFAR10) | CNN vs. Vision Transformer | Custom CNN vs. Mini-ViT (patch embedding + attention) | CIFAR-10 subset |
| [Lab 14](Lab-14-Ulcer-Detection) | **Final lab: multi-scale ulcer detection under specular reflections** | Sliding-window HOG/LBP + SVM with hard-negative mining, YOLO11, RT-DETR, IoU/GIoU/NMS | Synthetic or YOLO-format ulcer dataset |
| [Mid Lab](Mid-Lab-HOG-vs-SIFT-BloodMNIST) | HOG vs. SIFT for blood-cell classification | HOG, SIFT, linear SVM, robustness to rotation and noise | BloodMNIST |

## Running a lab
Open the lab's notebook and click **Open in Colab**, or clone the repo and run the notebook locally:

```bash
git clone https://github.com/shumailkhan845/Computer-Vision-Work.git
```

## History
This repository was created by merging the separate `CV-lab-*` and `CV-mid-lab` repositories, with their full commit history kept.
