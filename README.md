# Lightweight Hierarchical Deep Learning for Fetal Ultrasound Analysis

<p align="center">
  <strong>Morphology-Guided Multi-Task Learning for Fetal Brain Ultrasound Analysis</strong>
</p>

## Overview

This repository provides the implementation of a lightweight hierarchical deep learning framework for automated fetal ultrasound analysis.

The proposed framework integrates fetal brain standard-plane classification, cerebellum segmentation, and Dandy–Walker malformation (DWM) diagnosis into an anatomically guided workflow.

Unlike conventional approaches that address these tasks independently, the proposed method establishes a hierarchical pipeline in which standard-plane recognition determines whether an ultrasound image should proceed to detailed cerebellar assessment.

The framework consists of two main stages:

1. **Standard-Plane Classification:** A lightweight CNN–Transformer network identifies three standard fetal brain ultrasound planes: trans-thalamic (TT), trans-ventricular (TV), and trans-cerebellar (TC).
2. **Multi-Task Cerebellar Analysis:** Trans-cerebellar images are processed by CerebForge-MTL, which simultaneously performs cerebellar segmentation and Dandy–Walker malformation classification.

A key contribution of this work is the integration of segmentation-derived morphological information into image-level classification, allowing the diagnostic network to exploit anatomical characteristics of the predicted cerebellum.

## Proposed Framework

The overall architecture consists of two sequential stages.

### Stage 1: Standard Fetal Brain Plane Classification

The first stage employs a lightweight CNN–Transformer architecture based on MobileViTv2.

The network incorporates three main components:

- **Multi-Scale Pyramid (MSP):** Extracts complementary anatomical information using parallel convolutional branches with different kernel sizes (1×1, 3×3, and 5×5).
- **Cross-Attention Fusion (CAF):** Integrates local multi-scale features with global contextual representations through multi-head cross-attention.
- **Supervised Contrastive Learning (SupCon):** Enhances discriminative feature representations by encouraging intra-class compactness and inter-class separation.

The classifier identifies the input image as one of the following:

- Trans-thalamic (TT)
- Trans-ventricular (TV)
- Trans-cerebellar (TC)

Only images predicted as trans-cerebellar are forwarded to the second stage.

### Stage 2: CerebForge-MTL

CerebForge-MTL is a lightweight end-to-end multi-task architecture designed for simultaneous fetal cerebellum segmentation and Dandy–Walker malformation classification.

The architecture consists of the following components:

**1. Shared Encoder**

- MobileNetV3-Small backbone.
- Hierarchical feature extraction.
- Shared representations for segmentation and classification.

**2. Multi-Scale Feature Fusion**

- Two Bidirectional Feature Pyramid Network (BiFPN) stages.
- Multi-resolution feature aggregation.
- Convolutional Block Attention Module (CBAM).
- Horizontal and vertical Strip Pooling for long-range spatial context.

**3. Cerebellum Segmentation Branch**

- Lightweight decoder.
- Depth-wise separable convolutions.
- Skip connections for preserving anatomical boundaries.
- Pixel-level cerebellar probability map generation.

**4. Morphology-Guided Classification Branch**

The classification branch integrates three complementary feature streams:

- Deep semantic features extracted from the shared encoder.
- Segmentation-guided features derived from the predicted cerebellar probability map.
- Morphology-aware descriptors representing cerebellar geometry.

The morphology descriptor includes:

- Normalized area.
- Perimeter approximation based on Sobel gradient magnitudes.
- Compactness.

A StopGradient operation is applied to the predicted segmentation probability map before morphology extraction. This prevents classification gradients from directly modifying the segmentation decoder through the morphology-guided pathway.

The resulting representations are combined to distinguish between:

- Normal
- Dandy–Walker Malformation (DWM)

## Main Contributions

The main contributions of this work are:

- Development of a hierarchical framework connecting fetal brain standard-plane classification with downstream cerebellar analysis.
- Integration of multi-scale feature extraction and cross-attention fusion for improved discrimination among visually similar fetal brain planes.
- Introduction of CerebForge-MTL for joint cerebellum segmentation and DWM classification.
- Development of a morphology-guided classification strategy that explicitly incorporates segmentation-derived anatomical information into diagnostic prediction.
- Design of a computationally efficient multi-task architecture with approximately 1.0 million trainable parameters.

## Dataset Description

The proposed framework was evaluated using fetal ultrasound datasets and additional medical imaging datasets.

### 1. Fetal Brain Standard-Plane Classification

The publicly available fetal ultrasound dataset introduced by Burgos-Artizzu et al. was used.

A total of 2,950 fetal brain ultrasound images were selected, covering three anatomical planes:

- Trans-thalamic
- Trans-ventricular
- Trans-cerebellar

Training-only augmentation, including rotation, horizontal and vertical flipping, and zooming, expanded the training set to 4,770 images while maintaining class balance.

### 2. Cerebellum Segmentation and DWM Classification

A fetal cerebellum ultrasound dataset comprising 280 trans-cerebellar images was used.

The dataset includes:

| Category | Number of images |
|---|---:|
| Normal | 200 |
| Dandy–Walker Malformation | 80 |
| **Total** | **280** |

Each image was assigned an image-level diagnostic label. Cerebellar regions were manually annotated using ITK-SNAP by an expert experienced in fetal neurosonography. All segmentation masks underwent independent quality-control review by a senior fetal brain ultrasound expert.

The dataset was divided into:

| Subset | Normal | DWM | Total |
|---|---:|---:|---:|
| Training (70%) | 140 | 56 | 196 |
| Validation (15%) | 30 | 12 | 42 |
| Testing (15%) | 30 | 12 | 42 |
| **Total** | **200** | **80** | **280** |

Patient-level separation was established during dataset preparation. Frames originating from the same video sequence were assigned to a single partition to reduce information leakage.

Data augmentation was applied exclusively to the training set.

### 3. Additional Medical Imaging Datasets

To investigate the adaptability of CerebForge-MTL to other anatomical structures and imaging modalities, additional experiments were conducted on:

- BRISC2025: Brain tumor MRI dataset.
- BUSI: Breast ultrasound dataset.

CerebForge-MTL was independently retrained and evaluated on each dataset.

These experiments investigate architectural adaptability rather than zero-shot cross-domain generalization.

## Experimental Results

### 1. Standard-Plane Classification

The proposed CNN–Transformer classification network achieved the following results:

| Metric | Performance |
|---|---:|
| Accuracy | 94.96% |
| Precision | 94.93% |
| Recall | 94.96% |
| Macro F1-score | 94.98% |
| Trainable Parameters | 4.03 M |

### 2. Cerebellum Segmentation and DWM Classification

The proposed CerebForge-MTL achieved the following performance on the evaluated fetal ultrasound test set:

| Metric | Performance |
|---|---:|
| Dice Similarity Coefficient (DSC) | 90.74% ± 0.11 |
| Jaccard Index | 82.71% ± 0.15 |
| DWM Classification Accuracy | 100% |
| Trainable Parameters | ≈ 1.0 M |
| Computational Complexity | 2.94 GFLOPs |
| Inference Throughput | 340.42 FPS |

The reported classification accuracy corresponds to the evaluated test set and should be interpreted in the context of its limited sample size.

### 3. Additional Dataset Evaluation

**BRISC2025 (Brain MRI)**

| Metric | Performance |
|---|---:|
| Classification Accuracy | 97.24% |
| Classification F1-score | 95.93% |
| Segmentation Dice | 82.33% |
| Segmentation Jaccard | 71.18% |

**BUSI (Breast Ultrasound)**

| Metric | Performance |
|---|---:|
| Dice | 96.45% |
| Jaccard | 92.82% |
| Precision | 98.91% |
| Recall | 97.83% |
| Specificity | 99.31% |
| Pixel-level Accuracy | 98.97% |

These additional experiments demonstrate the adaptability of the multi-task architecture to different medical imaging applications.

## Evaluation Metrics

The proposed framework is evaluated using task-specific performance metrics.

**Classification:**
- Accuracy
- Precision
- Recall
- Macro F1-score

**Segmentation:**
- Dice Similarity Coefficient (DSC)
- Jaccard Index (IoU)

**Computational Efficiency:**
- Number of trainable parameters
- GFLOPs
- Inference throughput (FPS)

## Implementation Details

The experiments were implemented using PyTorch and TensorFlow/Keras and conducted in Google Colab with NVIDIA GPU acceleration.

The main implementation components include:

- MobileViTv2-based standard-plane classification.
- Multi-scale feature extraction and cross-attention fusion.
- Supervised contrastive learning.
- MobileNetV3-Small-based multi-task learning.
- BiFPN-based feature fusion.
- CBAM attention refinement.
- Strip Pooling.
- Morphology-guided feature extraction.
- Joint segmentation and classification optimization.

### Loss Functions

**Standard-Plane Classification**

- Cross-Entropy Loss with label smoothing.
- AdamW optimizer.
- Cosine annealing learning-rate scheduling with warm restarts.

**CerebForge-MTL**

- Binary Cross-Entropy Loss.
- Tversky Loss for cerebellum segmentation.
- Asymmetric Focal Loss for DWM classification.
- Adam optimizer with weighted multi-task objectives.

Model checkpointing and early stopping were employed based on validation performance.

## Installation

Clone the repository:

```bash
git clone https://github.com/amenevatanparast/Hierarchical-Fetal-Ultrasound.git

cd Hierarchical-Fetal-Ultrasound
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The exact dependency versions and installation instructions will be specified according to the released implementation.

## Repository Structure

The repository is organized to provide separate implementations for the main components of the proposed framework.

```text
Hierarchical-Fetal-Ultrasound/
│
├── README.md
│
├── Stage1_Plane_Classification/
│   ├── models/
│   ├── preprocessing/
│   ├── training/
│   └── evaluation/
│
├── Stage2_CerebForge_MTL/
│   ├── models/
│   ├── segmentation/
│   ├── classification/
│   ├── training/
│   └── evaluation/
│
├── experiments/
│   ├── ablation_studies/
│   ├── BRISC2025/
│   └── BUSI/
│
├── results/
│   ├── classification/
│   ├── segmentation/
│   └── visualizations/
│
├── requirements.txt
└── LICENSE
```

*The directory structure above describes the intended organization of the released code.*

## Usage

The complete workflow consists of two sequential stages.

**Step 1: Standard-Plane Classification**

Given a fetal brain ultrasound image, the first-stage classifier predicts its anatomical plane.

**Step 2: Multi-Task Analysis**

If the predicted plane is trans-cerebellar, the image is forwarded to CerebForge-MTL.

**Step 3: Cerebellum Segmentation**

The segmentation branch generates a pixel-level probability map of the cerebellar region.

**Step 4: DWM Classification**

The classification branch combines deep semantic, segmentation-guided, and morphology-aware representations to predict the diagnostic category.

Detailed training and inference scripts will be provided alongside the corresponding model implementations.

## Limitations

Despite the promising experimental results, several limitations should be considered:

- The fetal DWM dataset is relatively small and was assembled from heterogeneous publicly accessible sources.
- Clinical and acquisition metadata were not consistently available.
- Formal inter-observer variability analysis was not conducted.
- The two stages were evaluated independently on their respective task-specific datasets rather than as a complete sequential system.
- Further validation using larger, independent, multicenter clinical cohorts is necessary.

Therefore, the reported results should not be interpreted as evidence of clinical readiness or established end-to-end diagnostic performance.

## Citation

If you use this work in your research, please cite the corresponding publication:

```text
Vatanparast, A., et al.

"Lightweight Hierarchical Deep Learning with
Morphology-Guided Multi-Task Learning for
Fetal Ultrasound Analysis."

[Publication details to be added.]
```

## Author

**Amene Vatanparast**

Artificial Intelligence and Robotics

GitHub: https://github.com/amenevatanparast

## Acknowledgments

The authors acknowledge the researchers who made publicly accessible fetal ultrasound and medical imaging datasets available for scientific research.

## Disclaimer

This repository is intended for academic and research purposes only.

The proposed framework is an experimental computer-aided analysis approach and is not intended to replace professional medical assessment or clinical diagnosis.

## License

The license will be specified upon release of the source code.

