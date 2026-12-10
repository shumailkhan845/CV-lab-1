# Landmark Recognition Using the SIFT Algorithm

## Overview

This project implements a landmark recognition system using **Scale-Invariant Feature Transform (SIFT)** and OpenCV. The system identifies landmarks by comparing local visual features extracted from a query image with features stored in a reference image database.

It also uses **Brute-Force matching, Lowe's ratio test, homography, and RANSAC** to verify matches and estimate the landmark's location within the query image.

The project was developed as part of a computer vision lab assignment.

## Objectives

- Build an image database containing multiple images of different landmarks.
- Extract SIFT keypoints and descriptors from reference images.
- Visualize detected keypoints.
- Match query image features against the reference database.
- Rank candidate landmarks based on reliable feature matches.
- Reject unknown landmarks when the matching evidence is insufficient.
- Use homography and RANSAC for geometric verification and landmark localization.
- Evaluate recognition under different image transformations.

## Technologies Used

- **Python** — implementation
- **OpenCV** — image processing, SIFT, feature matching, and homography
- **NumPy** — numerical operations and coordinate transformations
- **Matplotlib** — image and keypoint visualization
- **Pandas** — evaluation results and tables
- **Google Colab** — development and execution environment

## Dataset Structure

The dataset contains 25 images organized into landmark-specific folders.

```text
image_dataset/
├── eifel/
│   ├── eifel_1.jpg
│   ├── eifel_2.jpg
│   └── ...
├── landmark_2/
│   ├── image_1.jpg
│   └── ...
├── landmark_3/
│   └── ...
├── landmark_4/
│   └── ...
└── landmark_5/
    └── ...
```

Replace the example folder names with the actual landmark classes in your dataset. Each folder represents one landmark, and its images serve as reference images for recognition.

The dataset loader reads supported image formats and groups the images according to their parent folder names.

## How It Works

### 1. Dataset Loading

The system loads images from the dataset folders and summarizes the number of images available for each landmark class.

### 2. SIFT Feature Extraction

Images are converted to grayscale before SIFT processing. SIFT detects distinctive local keypoints and calculates descriptors representing their surrounding image patterns.

The extracted keypoints and descriptors are stored with the image path and landmark label.

### 3. Query Image Processing

A query image is converted to grayscale, and its SIFT keypoints and descriptors are extracted using the same procedure as the reference images.

### 4. Feature Matching

A Brute-Force matcher compares query descriptors against reference descriptors. Lowe's ratio test filters ambiguous matches using the ratio:

\[
d_1 < 0.75 \times d_2
\]

where \(d_1\) and \(d_2\) are the distances of the best and second-best matches.

The reference images are ranked according to the number of reliable matches. If the best candidate does not meet the minimum matching threshold, the image is rejected as an unknown landmark.

### 5. Landmark Localization

Homography estimates a perspective transformation between matched reference-image points and query-image points.

RANSAC identifies geometrically consistent matches and rejects outliers. If the number of inliers or their ratio is insufficient, localization is rejected. Otherwise, the reference image's corner coordinates are projected onto the query image to draw a polygon around the detected landmark.

### 6. Evaluation

The system evaluates recognition under several conditions:

- Original image
- Rotated image
- Resized image
- Reduced-brightness image
- Different viewpoint
- Unknown landmark

The evaluation records the expected and predicted landmark, detected keypoints, reliable matches, RANSAC inliers, final decision, correctness, and processing time.

## Installation

Install the required Python libraries:

```bash
pip install opencv-contrib-python numpy matplotlib pandas
```

SIFT is available through OpenCV's contributed modules in standard modern OpenCV builds. If OpenCV is already installed in Google Colab, check whether `cv2.SIFT_create()` is available before reinstalling packages.

## Running the Project

1. Open the notebook in Google Colab.
2. Upload or mount the dataset in the expected directory.
3. Confirm that the dataset path matches the path configured in the notebook.
4. Run the cells in order, starting with dataset loading.
5. Generate and inspect the SIFT feature database.
6. Process a query image and run landmark recognition.
7. Perform geometric verification and localization.
8. Run the evaluation tests.
9. Save the output visualizations and evaluation table for submission.

## Evaluation Results

The evaluation table should contain the actual results produced by the notebook.

| Test case | Expected landmark | Predicted landmark | Reliable matches | RANSAC inliers | Decision |
|---|---|---|---:|---:|---|
| Original | Actual class | Actual output | Measured | Measured | Measured |
| Rotated | Actual class | Actual output | Measured | Measured | Measured |
| Resized | Actual class | Actual output | Measured | Measured | Measured |
| Reduced brightness | Actual class | Actual output | Measured | Measured | Measured |
| Different viewpoint | Actual class | Actual output | Measured | Measured | Measured |
| Unknown landmark | Unknown | Actual output | Measured | Measured | Measured |

*Replace the placeholders with the measured values from your evaluation notebook. Do not treat these placeholders as experimental results.*

## Limitations

- Recognition depends on the availability of distinctive visual features.
- Repetitive textures and similar-looking landmarks can produce incorrect matches.
- Large viewpoint changes, occlusion, blur, and severe lighting changes can reduce recognition accuracy.
- Matching every query against every reference image can become computationally expensive as the database grows.
- Fixed thresholds for reliable matches and RANSAC inliers may need adjustment for different datasets.
- A homography may be unreliable when matches are concentrated in a small region or when the scene does not satisfy the assumptions of a planar perspective transformation.

## Possible Improvements

- Use a larger and more diverse landmark dataset.
- Tune the Lowe ratio and geometric-verification thresholds using validation images.
- Evaluate precision, recall, accuracy, and unknown-landmark rejection performance.
- Index or cache reference descriptors to improve search efficiency.
- Compare SIFT with alternative feature extraction and matching approaches.
- Add a graphical interface for uploading query images and viewing predictions.

## Conclusion

This project demonstrates a traditional computer vision pipeline for landmark recognition. It combines local feature extraction, descriptor matching, outlier rejection, and geometric verification to identify landmarks and estimate their positions in query images. The evaluation tests help illustrate how image transformations and viewpoint changes affect recognition performance.

## Author

**Name:** Shumail Khan

**Course:** Computer Vision / Image Processing Lab

**Project:** Landmark Recognition Using the SIFT Algorithm
