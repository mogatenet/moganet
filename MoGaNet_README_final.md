# MoGaNet

**MoGaNet: Modality-Gated Cross-Attention Network for Multimodal Brain Tumor Segmentation**

## Overview

Accurate brain tumor segmentation from multimodal MRI remains challenging because tumor subregions have heterogeneous appearances, irregular boundaries, and different MRI sequences provide complementary information. **MoGaNet** is a 3D segmentation framework that performs modality-aware refinement at the bottleneck and along multi-scale skip connections.

MoGaNet consists of three key components:

- **Modality-Aware Spatial Attention (MASA)**  
  Uses FLAIR-derived queries to attend to keys and values from all four MRI modalities (FLAIR, T1, T1ce, and T2), enabling modality–spatial feature interaction at the bottleneck.

- **Modality Gate**  
  Adaptively recalibrates concatenated multimodal features at four skip-connection levels before decoder fusion.

- **Deep Supervision**  
  Optimizes the main prediction and three auxiliary decoder outputs during training to support multi-scale segmentation learning. Only the main output is used at inference.

The bottleneck representation is further refined using a global NMaFA path and a parallel local convolutional path.

## Architecture

<p align="center">
  <img src="fig/architecture.png" width="100%" alt="MoGaNet architecture">
</p>

The architecture uses independent encoders for four MRI modalities. **MASA** integrates bottleneck features using FLAIR-based queries and multimodal keys/values; an **NMaFA global path** and a **TwoConv local path** refine the fused representation. **Modality Gates** recalibrate features at four skip levels, and three auxiliary decoder heads provide **deep supervision** during training.

The model is implemented in `medical/model/nested_former.py`. The Python class is named `NestedFormer` for compatibility with trained checkpoints, while MASA appears as `MSCA` in the implementation.

## Data Preparation

We evaluate MoGaNet on **BraTS 2020** (369 subjects, five-fold cross-validation) and perform external validation on **UCSF-PDGM** (501 MRI examinations) without fine-tuning.

Please obtain the datasets separately from their official providers. The four input MRI modalities are **FLAIR, T1, T1ce, and T2**. Segmentation targets follow the BraTS convention:

- **WT (Whole Tumor):** labels 1, 2, and 4
- **TC (Tumor Core):** labels 1 and 4
- **ET (Enhancing Tumor):** label 4

Organize BraTS MRI data and the five-fold JSON manifest locally, for example:

```text
TrainingData/
├── brats2020_datajson.json
└── ... patient MRI image and label files ...
```

The manifest must include a `training` list with image paths, label paths, and a `fold` field (0–4) for each subject. Dataset files are **not included** in this repository.

## Installation

Use a CUDA-enabled Python environment with a compatible PyTorch and MONAI installation.

```bash
pip install torch
pip install -r requirements.txt
```

## Training

Train the five folds separately, using the same data and split manifest:

```bash
for fold in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 python main.py \
    --fold "$fold" \
    --data_dirs /path/to/TrainingData \
    --json_list /path/to/TrainingData/brats2020_datajson.json \
    --logdir "MoGaNet${fold}"
done
```

**Main training configuration:** AdamW; 300 epochs; learning rate `2.5e-4`; weight decay `1e-4`; batch size `1`; 30-epoch warmup followed by cosine scheduling; Dice Loss + Focal Loss; deep supervision loss weight `0.4` per auxiliary output.

**Validation:** 3D sliding-window inference with ROI `128 × 128 × 128`, overlap `0.625`, sigmoid activation, and a threshold of `0.5`.

The training script writes checkpoints under `runs/MoGaNet{fold}/`. `model.pt` is the validation-selected checkpoint; `final_model_best.pt` is the final-epoch model (despite its historical filename).

## Results

### BraTS 2020 (5-Fold Cross-Validation)

Mean ± sample standard deviation across five folds (`n=5`, `ddof=1`). **Higher Dice** and **lower HD95** indicate better segmentation. MedNeXt is not included among the ten comparison baselines.

### Dice (Mean ± Standard Deviation)

| Model | TC ↑ | WT ↑ | ET ↑ | Avg. ↑ |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 0.8414 ± 0.0235 | 0.8972 ± 0.0076 | 0.7969 ± 0.0201 | 0.8452 ± 0.0123 |
| U-Net++ | 0.8594 ± 0.0170 | 0.9072 ± 0.0112 | 0.8136 ± 0.0216 | 0.8601 ± 0.0095 |
| SegResNet | 0.8541 ± 0.0167 | 0.9047 ± 0.0059 | 0.8124 ± 0.0209 | 0.8571 ± 0.0107 |
| Attention U-Net | 0.8541 ± 0.0173 | 0.9065 ± 0.0072 | 0.8135 ± 0.0226 | 0.8580 ± 0.0087 |
| PANet | 0.8533 ± 0.0188 | 0.9083 ± 0.0085 | 0.8181 ± 0.0182 | 0.8599 ± 0.0095 |
| UNETR | 0.8337 ± 0.0186 | 0.9012 ± 0.0067 | 0.8071 ± 0.0214 | 0.8473 ± 0.0103 |
| Swin UNETR | 0.8503 ± 0.0206 | 0.9081 ± 0.0067 | 0.8174 ± 0.0191 | 0.8586 ± 0.0095 |
| NestedFormer | 0.8629 ± 0.0280 | 0.9053 ± 0.0100 | 0.8154 ± 0.0219 | 0.8612 ± 0.0145 |
| CKD-TransBTS | 0.8461 ± 0.0241 | 0.9040 ± 0.0064 | 0.8052 ± 0.0293 | 0.8518 ± 0.0151 |
| Diff-UNet | 0.8518 ± 0.0144 | 0.9057 ± 0.0084 | 0.8148 ± 0.0214 | 0.8574 ± 0.0074 |
| **MoGaNet (ours)** | **0.8710 ± 0.0160** | **0.9144 ± 0.0059** | **0.8303 ± 0.0190** | **0.8719 ± 0.0086** |

### HD95 (Mean ± Standard Deviation)

| Model | TC ↓ | WT ↓ | ET ↓ | Avg. ↓ |
| --- | ---: | ---: | ---: | ---: |
| U-Net | 10.4813 ± 5.9855 | 15.5768 ± 12.8834 | 6.5337 ± 2.1770 | 10.8640 ± 6.8652 |
| U-Net++ | 7.8979 ± 1.9691 | 8.5806 ± 1.4809 | 6.7662 ± 2.2204 | 7.7482 ± 1.5500 |
| SegResNet | 7.8908 ± 0.9283 | 8.2449 ± 1.4948 | 5.7386 ± 0.8379 | 7.2914 ± 0.3835 |
| Attention U-Net | 7.1068 ± 0.8409 | 7.9604 ± 1.3512 | 5.3530 ± 0.9694 | 6.8067 ± 0.4705 |
| PANet | 7.4279 ± 1.4959 | 7.1555 ± 1.1245 | 5.4364 ± 1.1846 | 6.6733 ± 0.7291 |
| UNETR | 8.4438 ± 1.4639 | 8.8271 ± 1.1587 | 6.2337 ± 1.5128 | 7.8349 ± 1.1122 |
| Swin UNETR | 7.5293 ± 1.5538 | 7.6304 ± 1.1672 | 5.2895 ± 0.9165 | 6.8164 ± 0.6227 |
| NestedFormer | 8.0417 ± 1.7093 | 8.8967 ± 1.2089 | 6.0584 ± 2.1230 | 7.6656 ± 1.5290 |
| CKD-TransBTS | 6.8356 ± 1.0143 | 8.8785 ± 1.1300 | 4.8774 ± 1.2592 | 6.8638 ± 0.6585 |
| Diff-UNet | 8.9336 ± 2.6022 | 8.2638 ± 2.1903 | 6.2762 ± 0.9083 | 7.8245 ± 1.7588 |
| **MoGaNet (ours)** | **5.2441 ± 0.7655** | **6.2384 ± 1.1803** | **4.1006 ± 0.7026** | **5.1944 ± 0.6544** |

**Statistical significance.** Patient-level paired Wilcoxon signed-rank tests using valid out-of-fold patient pairs found improvements over NestedFormer and PANet in average Dice and HD95 (Holm-adjusted `p < 0.001` for all four comparisons).

**Note:** Values are computed from the supplied fold-level records. The NestedFormer HD95 aggregate differs slightly from the manuscript table (7.6656 vs. 7.6689); verify its original fold log before final publication. The Swin UNETR HD95 results use the recovered fold logs.

### External Validation: UCSF-PDGM

External evaluation without fine-tuning (average over five trained fold models):

| Metric | TC | WT | ET | Average |
| --- | ---: | ---: | ---: | ---: |
| Dice ↑ | 0.7438 | 0.8948 | 0.7159 | **0.7848** |
| HD95 ↓ | 4.3145 | 7.0899 | 3.1446 | **4.8497** |

## Repository Structure

```text
MoGaNet/
├── fig/
│   └── architecture.png
├── main.py
├── medical/
│   ├── model/
│   │   ├── nested_former.py
│   │   ├── encoder/
│   │   └── fusion/
│   ├── trainer.py
│   ├── losses.py
│   └── optimizers/
├── utils/
│   ├── data_utils.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Reproducibility Notes

The repository contains the model and training/validation implementation but does **not** include MRI data, pretrained checkpoints, or a standalone inference entry point. The released source has been checked for Python syntax; full end-to-end reproducibility requires compatible dependencies, the official dataset split, and matching metric/empty-mask conventions.
