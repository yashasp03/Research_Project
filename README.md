# Artificial Intelligence in Satellite Imagery: A Tool for Deforestation Detection

MSc Artificial Intelligence dissertation project — Brunel University London, Department of Computer Science (Academic Year 2023-2024).

**Author:** Yashas Parameshwara

## Overview

Deforestation is a serious threat to environmental conservation, and satellite imagery offers a scalable way to monitor it. This project builds and compares deep learning models that segment satellite images to detect deforested regions.

Image segmentation is used to divide satellite images into discrete regions (forested vs. deforested), and several architectures are trained and evaluated on the task:

- **U-Net** — trained twice: once on the raw (imbalanced) dataset, and again after hybrid sampling is applied to correct class imbalance
- **SegNet**
- **PSPNet** (Pyramid Scene Parsing Network)
- **EfficientNet + FPN** (Feature Pyramid Network)
- **HRFormer** (High-Resolution Transformer)

Models are evaluated and compared using IoU, Precision, Recall, and F1-Score.

The full write-up is available in [`Dissertation_Report.pdf`](./Dissertation_Report.pdf) (redacted of university branding, personal signature, and the ethics-approval letter — the technical content is unchanged).

## Project Walkthrough

The pipeline is broken into 12 steps, in the order they were carried out. Each step has a `.md` file describing what it does and why, and a `.py` file with the corresponding code.

| Step | Description | Code |
|---|---|---|
| 1 | [Data Loading & Preprocessing](./Data_Preprocessing.md) | [Data_Preprocessing.py](./Data_Preprocessing.py) |
| 2 | [Clustering-Based Segmentation (K-Means)](./Clustering_Segmentation.md) | [Clustering_Segmentation.py](./Clustering_Segmentation.py) |
| 3 | [Binary Mask Generation](./Mask_Generation.md) | [Mask_Generation.py](./Mask_Generation.py) |
| 4 | [Quantity / Class-Imbalance Analysis](./Quantity_Analysis.md) | [Quantity_Analysis.py](./Quantity_Analysis.py) |
| 5 | [Baseline U-Net (assessing data imbalance)](./UNet.md) | [UNet.py](./UNet.py) |
| 6 | [Hybrid Sampling](./Hybrid_Sampling.md) | [Hybrid_Sampling.py](./Hybrid_Sampling.py) |
| 7 | [U-Net (after hybrid sampling)](./UNet_Hybrid_Sampling.md) | [UNet_Hybrid_Sampling.py](./UNet_Hybrid_Sampling.py) |
| 8 | [SegNet](./SegNet.md) | [SegNet.py](./SegNet.py) |
| 9 | [PSPNet](./PSPNet.md) | [PSPNet.py](./PSPNet.py) |
| 10 | [EfficientNet + FPN](./EfficientNet_FPN.md) | [EfficientNet_FPN.py](./EfficientNet_FPN.py) |
| 11 | [HRFormer](./HRFormer.md) | [HRFormer.py](./HRFormer.py) |
| 12 | [Cross-Model Evaluation & Comparison](./Model_Comparison.md) | [Model_Comparison.py](./Model_Comparison.py) |

## Guidelines to Use This Project

### Requirements

```bash
pip install tensorflow numpy opencv-python pillow scikit-learn matplotlib seaborn pandas
```

### Dataset

The scripts expect an Amazon Forest satellite imagery dataset with paired images and deforestation masks, split into `Training`, `Validation`, and `Test` folders. Update the dataset paths at the top of `step_01_data_preprocessing.py` to point at your local copy (the original project was developed in Google Colab against a Google Drive path — see the code for the placeholder paths to replace).

### Running the pipeline

The steps are meant to be run in order, since later steps depend on variables/artifacts produced by earlier ones (e.g. `training_Images`, `binary_masks_train`, `balanced_images`):

1. Run `Data_Preprocessing.py` → `Clustering_Segmentation.py` → `Mask_Generation.py` → `Quantity_Analysis.py` to load the data, segment it with K-Means, generate binary masks, and analyze class imbalance.
2. Run `UNet.py` to train a baseline U-Net directly on the imbalanced data.
3. Run `Hybrid_Sampling.py` to apply hybrid (over/under) sampling to correct the imbalance.
4. Run `UNet_Hybrid_Sampling.py` to retrain U-Net on the balanced dataset.
5. Run `SegNet.py`, `PSPNet.py`, `EfficientNet_FPN.py`, and `HRFormer.py` to train each remaining architecture on the same balanced dataset.
6. Run `Model_Comparison.py` to load each model's saved predictions and compare IoU/Precision/Recall/F1 across all five models.

Each modelling script (`UNet.py`, `UNet_Hybrid_Sampling.py`, `SegNet.py`, `PSPNet.py`, `EfficientNet_FPN.py`, `HRFormer.py`) saves its predictions to CSV so `Model_Comparison.py` can load them without needing to keep every model in memory at once.

### Note on the code

This code was originally developed and run in Google Colab (it uses `google.colab.files.download` to export CSVs, and Drive-mounted dataset paths). To run it locally, replace those Colab-specific calls with plain file writes and local paths.
