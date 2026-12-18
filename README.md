# Efficient Transformer–CNN Hybrid for 3D Medical Image Segmentation

This project implements a deep learning pipeline for 3D medical image segmentation using the BraTS 2020 dataset. The workflow compares a baseline 3D U-Net against a Transformer–CNN hybrid model with a lightweight attention module.

The project evaluates segmentation performance using Dice score, while also analyzing computational efficiency through parameter count, inference time, throughput, and memory usage.

A key contribution of this work is a **parameter-comparable design**, ensuring a fair comparison between CNN and Transformer-based architectures.

---

## The workflow includes:

- Download and prepare the BraTS 2020 dataset from Kaggle  
- Load multi-modal MRI volumes (T1, T1ce, T2, FLAIR) using nibabel  
- Normalize and preprocess 3D medical images  

Train two models:
- Baseline 3D U-Net  
- Transformer–CNN hybrid (with bottleneck attention)  

- Implement a parameter-matched hybrid model  
- Train both models for 15 epochs  
- Track training loss and Dice score  
- Evaluate segmentation performance  

Measure efficiency:
- Parameter count  
- Inference time  
- Throughput  
- GPU memory usage  

Compare performance vs efficiency trade-offs  

---

## Dataset

The dataset used is from Kaggle:  
BraTS 2020 – Brain Tumor Segmentation

- Multi-modal 3D MRI scans  
- Modalities: T1, T1ce, T2, FLAIR  
- Voxel-wise tumor segmentation labels  

Label mapping:
- 0: Background  
- 1: Tumor Core  
- 2: Edema  
- 3: Enhancing Tumor  

Dataset download is handled programmatically using the Kaggle API.

---

## Setup

You can install dependencies using either **conda** or **pip**:

### Option 1: Conda (recommended)

```bash
conda env create -f environment.yml  
conda activate transformer_cnn_medseg  
```

### Option 2: pip

```bash
pip install -r requirements.txt  
```

---

## Configuration

### Kaggle Authentication

This project requires Kaggle API credentials to download the dataset.

In `train_hybrid_unet.py`, replace:

KAGGLE_USERNAME = "YOUR_USERNAME"  
KAGGLE_KEY = "YOUR_KAGGLE_KEY"  

---

## Usage

Run the main script `train_hybrid_unet.py` to:

- Download and extract the BraTS dataset  
- Load and preprocess MRI volumes  
- Initialize baseline and hybrid models  
- Train both models for 15 epochs  
- Track training loss and Dice score  
- Evaluate segmentation performance  
- Measure efficiency metrics  

---

## Output

### Training Curves
- Training Loss  
- Mean Dice Score  

### Dataset Visualization
- MRI slice (FLAIR)
- Ground truth segmentation
- Overlay visualization  

### Quantitative Results
- Final Dice Score  
- Parameter count  
- Inference time  
- Throughput  
- GPU memory usage  

---

## Comparative Analysis

The project demonstrates:

- Improved Dice performance using the hybrid model  
- Slightly reduced parameter count via parameter matching  
- Increased inference time due to attention overhead  

This highlights a key insight:

Parameter efficiency does not necessarily imply computational efficiency.

---

## Key Contribution

This project introduces a **parameter-comparable Transformer–CNN design**, ensuring a fair and controlled evaluation of performance vs efficiency.

---

## Results Summary

| Model | Dice | Params (M) | Time (s) |
|------|------|------------|---------|
| Baseline U-Net | 0.1788 | 5.602 | 0.066 |
| Hybrid (Param-Matched) | 0.2170 | 5.505 | 0.080 |

> **Evidence class.** These values are as reported from the original run. The run outputs and logs are not stored in this repository, so the values have not been independently recomputed.

---

## Report

- [`Efficient_Transformer_CNN_Hybrid_MedSeg.pdf`](./Efficient_Transformer_CNN_Hybrid_MedSeg.pdf): project report (3 pages).

The previously listed `final_report.pdf` and `final_presentation.pptx` are not included in this repository.

---

## Notes

- Training is performed on a subset of the dataset for computational feasibility  
- Results may improve with longer training or full dataset usage  
- Designed for reproducibility and clarity  

---

## References

- U-Net (Ronneberger et al., 2015)  
- BraTS 2020 Dataset  
- PyTorch Documentation

---

## Repository Contents

| File | Description |
|------|-------------|
| `train_hybrid_unet.py` | Training and evaluation script. It was written for Google Colab: it contains `!` shell commands and uses `/content/` paths. |
| `Efficient_Transformer_CNN_Hybrid_MedSeg.pdf` | Project report. |
| `requirements.txt`, `environment.yml` | Pinned dependencies. |
| `CITATION.cff` | Citation metadata. |
| `LICENSE` | MIT License. |
