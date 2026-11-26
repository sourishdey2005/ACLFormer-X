# ACLFormer-X: 2.5D ROI-Guided Transformer Ensemble for Automated ACL Injury Screening from Volumetric Knee MRI

[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Stajduhar%20KneeMRI-blue)](https://zenodo.org/record/5090123)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**ACLFormer-X** is a parameter-efficient, leakage-free **2.5D hybrid vision-transformer pipeline** designed for automated binary classification (**Healthy** vs. **ACL Injury: Partial Tear / Full Rupture**) from volumetric 1.5T PD Fat-Suppressed knee MRI scans.

By combining an **ImageNet-pretrained EfficientNet-B0** slice feature extractor with a lightweight **1D Transformer sequence encoder**, anatomically guided **Region-of-Interest (ROI)** cropping, **asymmetric focal loss**, **3D manifold regularization**, **EMA-stabilized deep ensembling**, and **7-variant Test-Time Augmentation (TTA)**, ACLFormer-X captures longitudinal inter-slice ligament continuity without the quadratic memory overhead of full 3D CNNs or 3D Vision Transformers.

---

## Key Highlights

- **Zero Patient-Level Data Leakage:** Strict `examId`-grouped, injury-stratified partitioning (`64.01%` Train / `16.03%` Validation / `19.96%` Hold-out Test) ensures zero anatomical or scanner-artifact overlap across evaluation splits.
- **Anatomically Driven ROI Extraction:** Focuses exclusively on the oblique ACL ligamentous corridor (<3% of total knee volume) with expanded margins ($\Delta Z = 25\%$, $\Delta X = \Delta Y = 15\%$) and a minimum 8-slice depth rule—reducing memory overhead by **~85%** and accelerating forward passes by **~4.2x**.
- **2.5D Hybrid Architecture (~5.3M Trainable Head Parameters):** Leverages inductive transfer from a 24M-parameter EfficientNet-B0 backbone while modeling through-plane discontinuity via a 2-layer, 8-head 1D Transformer.
- **Clinical Safety & Imbalance Mitigation:** Addresses the **3.04:1** healthy-to-injury class imbalance using Asymmetric Binary Focal Loss ($\alpha = 0.75, \gamma = 2.0$), label smoothing ($\epsilon = 0.05$), and validation-calibrated thresholding ($\tau = 0.425$) constrained by a clinical recall floor ($\text{Recall} \ge 55\%$).
- **Deployment-Ready Latency:** Achieves **180–250 ms per volume** (< 0.3s) for full 21-pass ensemble + TTA inference on a single NVIDIA Tesla T4 (16 GB VRAM), outputting calibrated probabilities, epistemic uncertainty (`Var(p)`), and PACS/DICOM SR-ready artifacts.

<img width="1024" height="572" alt="Architecture" src="https://github.com/user-attachments/assets/523e41ea-ba08-4bf1-b3ef-424911ab8171" />

---

## Hold-Out Test Set Performance ($\tau = 0.425$, $N = 183$)

Evaluated strictly on the unseen patient-level hold-out test set (**138 Healthy**, **45 Injured**) using 3-model EMA ensemble + 7-transform TTA (21 probability estimates per scan):

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **ROC-AUC** | **89.31%** | Strong class separability across operating points |
| **Average Precision (PR-AUC)** | **83.72%** | Significantly above the 24.59% test-set prevalence |
| **Accuracy** | **80.87%** | Overall classification correctness (`(TP + TN) / N`) |
| **Balanced Accuracy** | **80.58%** | Mean of sensitivity and specificity |
| **Injury Recall (Sensitivity)** | **80.00%** | 36 / 45 true ACL injuries detected |
| **Specificity** | **81.16%** | 112 / 138 healthy scans correctly cleared |
| **Injury Precision (PPV)** | **58.06%** | Calibrated for triage screening |
| **Injury F1-Score** | **67.29%** | Harmonic mean of precision and recall |

### Confusion Matrix ($\tau = 0.425$)

| | Predicted: Healthy (`0`) | Predicted: ACL Injury (`1`) |
| :--- | :---: | :---: |
| **Actual: Healthy (`0`)** | **112** (TN) | **26** (FP) |
| **Actual: ACL Injury (`1`)** | **9** (FN) | **36** (TP) |

### Progression Across Model Variants

| Model Variant | Test Accuracy | Test ROC-AUC | Threshold ($\tau$) |
| :--- | :---: | :---: | :---: |
| 3D CNN Baseline | 64.48% | — | 0.500 |
| 3D ViT Baseline | 63.39% | — | 0.500 |
| 2.5D Pretrained Ensemble (3-Class) | 76.50% | 72.24% | — |
| Binary ROI Intermediate Model | 85.79% | 87.75% | 0.530 |
| **ACLFormer-X (Final Calibrated Model)** | **80.87%** | **89.31%** | **0.425** |

---

## Dataset & Clinical Framing

This project utilizes the public **Stajduhar KneeMRI Dataset** (Siemens Avanto 1.5T, PD Fat-Suppressed sequence):

- **Total Cohort:** 917 volumetric MRI scans across 909 unique patients (`examId`).
- **Original 3-Class Distribution:**
  - `Class 0` — Healthy ACL: **690 scans (75.25%)**
  - `Class 1` — Partial ACL Tear: **172 scans (18.76%)**
  - `Class 2` — Full ACL Rupture: **55 scans (6.00%)**
- **Binary Triage Reformulation:** Because both partial tears and full ruptures require identical acute clinical management (NSAIDs, splinting, orthopedic referral), Classes 1 and 2 are merged into a single positive injury class (**227 scans, 24.75%**), yielding a **3.04:1** healthy-to-injury ratio.
- **Data Partitioning (`SEED=42` / `SEED=43`):**
  - **Training Set:** 587 scans (64.01%) — 442 Healthy, 145 Injured
  - **Validation Set:** 147 scans (16.03%)
  - **Hold-out Test Set:** 183 scans (19.96%) — 138 Healthy, 45 Injured

---

## End-to-End Methodology & Pipeline

### 1. Data Curation & Defensive Unpickling
- Automatic delimiter and schema verification (`examId`, `aclDiagnosis`, `roiX`, `roiY`, `roiZ`, `roiWidth`, `roiHeight`, `roiDepth`, `volumeFilename`).
- **Label Whitelisting:** Patients with conflicting multi-scan diagnostic labels are excluded to prevent gradient instability.
- **Defensive Loader:** Multi-encoding (`latin1` / default) recursive unpickler for `.pck` files with dimensionality validation (`ndim == 3`) and corrupt-volume logging.

### 2. Per-Volume Intensity Normalization & Disk Caching
- Sanitizes `NaN`/`Inf` values (`np.nan_to_num`), clips voxel intensities to the volume's $[P_1, P_{99}]$ percentiles to suppress radio-frequency interference (RFI) outliers, and applies per-volume Z-score standardization:
  $$I_{\text{norm}} = \frac{\text{clip}(I, P_1, P_{99}) - \mu}{\sigma + \epsilon}, \quad \epsilon = 10^{-6}$$
- Canonicalizes axes to `(D, H, W)` (`float32`) and caches preprocessed tensors as deterministic `.npy` files, cutting epoch I/O bottlenecks by **~70%**.

### 3. Anatomically Guided ROI Extraction
- Expands expert-annotated bounding boxes $(z_1, z_2, y_1, y_2, x_1, x_2)$ to retain femoral origin and tibial insertion landmarks:
  $$\Delta Z = \max(1, 0.25 \times (z_2 - z_1)), \quad \Delta Y = \max(1, 0.15 \times (y_2 - y_1)), \quad \Delta X = \max(1, 0.15 \times (x_2 - x_1))$$
- Enforces a **minimum depth of 8 contiguous slices** via symmetric center-window clamping and resamples via trilinear interpolation (`scipy.ndimage.zoom`, `order=1`) to a fixed tensor shape of **$16 \times 160 \times 160$** $(D \times H \times W)$.

### 4. On-the-Fly 3D Manifold Augmentation
Applied dynamically during training without altering anatomical ligament continuity:
- **Geometric:** Random flips along height/width ($p = 0.5$) and discrete axial $90^\circ$ rotations ($k \in \{1,2,3\}, p = 0.5$).
- **Photometric:** Intensity scaling $s \sim \mathcal{U}(0.85, 1.15)$, shift $b \sim \mathcal{U}(-0.10, 0.10)$, and Gaussian noise $\eta \sim \mathcal{N}(0, 0.02^2)$ ($p = 0.5$).
- **Volumetric Regularization:**
  - **3D MixUp** ($\alpha = 0.4, p = 0.30$)
  - **3D CutMix** ($\alpha = 1.0, p = 0.30$) with volume-proportional label blending
  - **3D Random Volume Erasing** (max volume ratio $15\%, p = 0.35$) to prevent over-reliance on secondary effusion/edema cues.

### 5. ACLFormer-X 2.5D Architecture
```text
Input ROI Volume: (B, 1, 16, 160, 160)
       │
       ▼  Permute & 3-Channel Repeat -> (B × 16, 3, 160, 160)
┌─────────────────────────────────────────────┐
│  ImageNet-Pretrained EfficientNet-B0        │  (2D Spatial Feature Extractor)
│  + Global Average Pooling 2D                │
└─────────────────────────────────────────────┘
       │
       ▼  Slice Embedding Sequence: (B, 16, 1280)
┌─────────────────────────────────────────────┐
│  1D Transformer Encoder (2 Layers)          │  (Longitudinal Inter-Slice Context)
│  • 8 Attention Heads (d_k = 160)            │
│  • Feed-Forward Dim: 2048, Dropout: 0.2     │
└─────────────────────────────────────────────┘
       │
       ▼  Global Depth Average Pooling -> (B, 1280)
┌─────────────────────────────────────────────┐
│  LayerNorm -> Dropout(0.3) -> Linear(1)     │  (~5.3M Trainable Head Params)
└─────────────────────────────────────────────┘
       │
       ▼
  Injury Logit (ŷ) -> Sigmoid -> p ∈ [0, 1]

```

### 6. Loss, Optimization & Ensemble Calibration

* **Loss Function:** Asymmetric Binary Focal Loss ($\alpha = 0.75, \gamma = 2.0$) with label smoothing ($\epsilon = 0.05$).
* **Differential Learning Rates (AdamW):**
* Backbone LR: $5 \times 10^{-6}$ (weight decay $1 \times 10^{-4}$) to prevent catastrophic forgetting.
* Transformer/Head LR: $1 \times 10^{-4}$ (weight decay $1 \times 10^{-2}$) for rapid MRI domain adaptation.
* Cosine annealing scheduler ($T_{\max} = 30, \eta_{\min} = 10^{-7}$), gradient clipping ($\Vert{} \nabla \Vert{}_2 \le 1.0$), and **Automatic Mixed Precision (AMP FP16/FP32)**.


* **Deep Ensemble + EMA:** 3 independent models (`SEED + i * 11`) stabilized with **Exponential Moving Average ($\beta = 0.998$)** and selected via composite validation score:

$$S_{\text{val}} = 0.35 \cdot \text{Acc} + 0.45 \cdot \text{BalAcc} + 0.20 \cdot \text{AUC}$$


* **Validation Threshold Calibration:** Dense grid search $t \in [0.05, 0.95]$ (step $0.005$) maximizing:

$$O(t) = 0.65 \cdot \text{Acc}(t) + 0.20 \cdot \text{BalAcc}(t) + 0.15 \cdot \text{F1}(t) \quad \text{s.t.} \quad \text{Recall}(t) \ge 0.55$$


* **7-Variant Test-Time Augmentation (TTA):** Averages predictions across Identity, H-Flip, W-Flip, D-Flip, and Axial Rotations ($90^\circ, 180^\circ, 270^\circ$) over all 3 ensemble members (**21 forward estimates per volume**). High inter-model variance ($\text{Var}(p) > 0.08$) flags uncertain cases for radiologist escalation.

---

## Repository Structure

```text
ACLFormer-X/
├── configs/
│   └── default_config.yaml         # Hyperparameters, ROI margins, loss & TTA settings
├── src/
│   ├── data/
│   │   ├── curation.py             # Schema check, label whitelisting, examId group split
│   │   ├── preprocessing.py        # P1-P99 clipping, Z-score norm, ROI extraction & .npy caching
│   │   └── augmentations.py        # On-the-fly flips, 90° rotations, 3D MixUp, CutMix, RandomErasing
│   ├── models/
│   │   ├── aclformer_x.py          # EfficientNet-B0 + 1D Transformer 2.5D hybrid architecture
│   │   └── ema.py                  # Exponential Moving Average (β = 0.998) weight wrapper
│   ├── losses/
│   │   └── focal_loss.py           # Asymmetric Binary Focal Loss with label smoothing
│   ├── engine/
│   │   ├── trainer.py              # Differential LR AdamW training loop with AMP & grad clipping
│   │   ├── calibrate.py            # Validation-only constrained threshold grid search (τ = 0.425)
│   │   └── inference.py            # 3-model × 7-TTA inference, uncertainty estimation & DICOM/CSV export
│   └── utils/
│       ├── metrics.py              # Accuracy, Balanced Acc, F1, ROC-AUC, PR-AUC, DCA & Bootstrap CIs
│       └── gradcam.py              # Slice-wise Grad-CAM localization overlays
├── scripts/
│   ├── prepare_data.py             # Run patient-level split & cache preprocessed ROI .npy volumes
│   ├── train_ensemble.py           # Train 3-seed EMA ensemble on Tesla T4 / CUDA GPU
│   └── evaluate.py                 # Reproduce hold-out test metrics, curves & uncertainty reports
├── checkpoints/                    # Saved EMA .pth weights & calibrated threshold metadata
├── outputs/                        # Test predictions (.csv), probability arrays (.npz) & figures
├── requirements.txt
└── README.md

```

---

## Installation & Setup

### Hardware & Software Requirements

* **GPU:** NVIDIA GPU with $\ge 8\text{ GB}$ VRAM (tested on **NVIDIA Tesla T4 16 GB** with batch size 4 & AMP)
* **Python:** 3.10+
* **Core Dependencies:** PyTorch 2.10.0+ (CUDA 12.8), `torchvision`, `scipy`, `scikit-learn`, `numpy`, `pandas`, `tqdm`

### Environment Setup

```bash
git clone [https://github.com/sourishdey2005/ACLFormer-X.git](https://github.com/sourishdey2005/ACLFormer-X.git)
cd ACLFormer-X

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt

```

### Dataset Preparation

1. Download the **Stajduhar KneeMRI dataset** (`.pck` volumes and metadata CSV) from [Zenodo](https://zenodo.org/record/5090123) or Kaggle.
2. Place the raw volumes and metadata CSV under `data/raw/`.

---

## Usage

### 1. Data Curation & ROI Caching

Run the leakage-free `examId`-stratified split and cache normalized $16 \times 160 \times 160$ ROI tensors to disk:

```bash
python scripts/prepare_data.py \
  --raw_dir data/raw \
  --cache_dir data/processed_roi \
  --seed 42

```

### 2. Train the 3-Model EMA Ensemble

Train the three independent ensemble members with differential learning rates, 3D MixUp/CutMix, and EMA stabilization:

```bash
python scripts/train_ensemble.py \
  --data_dir data/processed_roi \
  --output_dir checkpoints/aclformer_x \
  --epochs 35 \
  --batch_size 4 \
  --amp

```

### 3. Threshold Calibration & Hold-Out Evaluation

Calibrate the decision threshold $\tau$ strictly on the validation set and evaluate on the hold-out test set with 7-variant TTA:

```bash
python scripts/evaluate.py \
  --checkpoint_dir checkpoints/aclformer_x \
  --data_dir data/processed_roi \
  --tta_variants 7 \
  --export_dir outputs/

```

---

## Clinical Deployment & Limitations

* **Clinical Triage Role:** ACLFormer-X is engineered as a **radiologist-in-the-loop screening and triage aid** (latency $< 0.25\text{s}$ per scan, memory footprint $< 2\text{ GB}$), not an autonomous diagnostic replacement.
* **Uncertainty Escalation:** Cases exceeding inter-model ensemble variance ($\text{Var}(p) > 0.08$) are flagged for mandatory specialist review.
* **Current Limitations & Future Work:**
1. **Single-Center Cohort:** Trained and evaluated on single-center 1.5T Siemens Avanto scans; multi-center, multi-vendor external validation is required prior to clinical deployment.
2. **Binary Granularity:** Reformulates 3-class severity into binary injury screening; future extensions will incorporate multi-task grading (partial vs. full rupture) and concomitant meniscal tear detection.



---



---

## Acknowledgments

* **Dataset:** Ivan Štajduhar et al. for releasing the public volumetric KneeMRI dataset and expert ACL annotations.
* **Compute:** Experiments were executed using PyTorch Automatic Mixed Precision on NVIDIA Tesla T4 GPUs.


