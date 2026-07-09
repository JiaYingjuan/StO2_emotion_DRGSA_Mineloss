# Prior-Guided and Class-Balanced Learning for Facial StO2-based Emotion Recognition

This repository contains the PyTorch implementation of a facial tissue oxygen saturation (StO2)-based emotion recognition framework. The model is designed for small-sample physiological emotion recognition, where each sample consists of a baseline StO2 map and an emotion-evoked StO2 map.

The framework combines physiologically guided spatial attention, explicit baseline-to-emotion change encoding, contrastive representation learning, and a class-balanced value-budget loss for imbalanced emotion classification.

---

## Highlights

### 1. Dynamic ROI-Guided Spatial Attention (DRG-SA)

Facial StO2 changes are not spatially uniform. Some facial regions may be more physiologically informative for emotion-related oxygenation changes than others.

This repository implements a **Dynamic ROI-Guided Spatial Attention** module that injects ROI-level physiological priors into the spatial attention logits. ROI regions are loaded from `selected_blocks.xlsx`, merged into bounding boxes, and projected onto backbone feature maps. Instead of using fixed masks as hard constraints, the ROI priors are introduced as learnable and sample-adaptive bias terms.

Key properties:

- ROI priors are loaded from an external Excel file.
- Each ROI has a learnable base bias.
- ROI weights are dynamically modulated using statistics from the baseline-to-emotion change map.
- The attention remains soft and evidence-driven rather than being restricted to predefined regions only.
- The module is integrated into a CBAM-style channel-spatial attention block.

---

### 2. Explicit Change Encoding Branch (ECE)

Emotion recognition from StO2 images should not rely only on the emotion-state image itself. The physiological response is often reflected in how the emotion state changes relative to the baseline.

The model therefore includes an **Explicit Change Encoding Branch** that directly operates on the original StO2 spatial domain.

Given a baseline map `b` and an emotion map `e`, the model builds a two-channel change map:

```text
channel 0: d_sign = sign(e - b), ternarized as {-1, 0, +1}
channel 1: d_mag  = |e - b|
```

The two-channel change map is then encoded by a lightweight CNN composed of Conv-GN-ReLU blocks and depthwise separable convolution blocks. The resulting feature `z_change` is fused with the backbone representations for final emotion classification.

Default classification feature:

```text
[z_base, z_emo, z_delta, z_change]
```

where:

```text
z_delta = z_emo - z_base
```

This design allows the classifier to jointly use:

- baseline representation,
- emotion-state representation,
- embedding-level change,
- explicit spatial-domain StO2 change.

---

### 3. Mine Loss: Value-Budget Class-Balanced Cross-Entropy

Small-sample physiological emotion datasets often suffer from unstable optimization and class imbalance. Standard cross-entropy treats all samples equally, while many reweighting methods only use fixed class-level weights.

This repository provides **MineValueBudgetCELoss**, a class-wise value-budget cross-entropy loss. The main idea is to assign each class a finite learning value budget and progressively consume the budget as the model learns that class.

For each class, a value table is constructed using an exponential decay function. Early learning progress receives larger value, while later repeated learning from the same class receives gradually smaller value. This encourages the optimizer to avoid letting dominant or easier classes monopolize the learning process.

Conceptually, Mine loss introduces:

- a class-wise value budget,
- a diminishing-return mechanism,
- progress-aware sample weighting,
- optional soft progress based on predicted probability,
- normalized per-batch weighting for stable optimization.

The loss is especially useful when the dataset is small and the class distribution is not perfectly balanced.

---

## Why Mine Loss Helps

Mine loss was compared with several representative imbalance-aware losses, including Weighted CE, Focal Loss, CB-CE, CB-Focal, LDAM-DRW, Balanced Softmax, Logit-Adjusted Loss, and DBM Loss. It differs from these methods in an important way:

| Method | Main behavior | Limitation |
|---|---|---|
| Cross-Entropy | Treats all samples equally | Can be biased toward frequent or easy classes |
| Weighted CE | Assigns class-dependent weights inversely related to class frequency | Uses fixed class-level weights and does not consider learning progress |
| Focal Loss | Down-weights easy samples and emphasizes hard samples | Focuses on sample difficulty but does not explicitly control class-level learning resources |
| CB-CE | Reweights classes using the effective number of samples | Reduces over-compensation for minority classes but still uses static class weights |
| CB-Focal | Combines effective-number-based reweighting with focal modulation | Considers class frequency and hard samples, but lacks an explicit learning-budget mechanism |
| LDAM-DRW | Uses larger margins for minority classes and deferred reweighting | Mainly adjusts decision margins and training schedule rather than modeling remaining class value |
| Balanced Softmax | Incorporates class sample counts into the softmax normalization | Corrects prior bias probabilistically, but does not dynamically track class-wise learning progress |
| Logit-Adjusted Loss | Adjusts logits using training-set class priors | Simple and effective, but the adjustment is prior-based and static |
| DBM Loss | Dynamically adjusts margins by considering class imbalance and sample difficulty | Emphasizes minority and hard samples through margin design, but does not use a class-wise value-budget process |
| Mine Loss | Uses class-wise value budgets with diminishing returns and progress-aware weighting | Slightly more complex, but more adaptive for small imbalanced datasets |

Mine loss does not simply increase the weight of minority classes. Instead, it models the **remaining learning value** of each class during training. Once a class has already received sufficient learning progress, its remaining value decreases, leaving more effective learning capacity for other classes.

---
## Environment
matplotlib                3.10.6 

openpyxl                  3.1.5

python                    3.10.14 

scikit-learn              1.7.1  

scipy                     1.12.0    

torch                     2.3.0+cu118 

torchaudio                2.3.0+cu118

torchvision               0.18.0+cu118  


## Repository Structure

```text
.
├── backbone_DRGSA.py        # Backbone networks and Dynamic ROI-Guided Spatial Attention
├── data_load_norm.py        # StO2 paired baseline-emotion dataset loader
├── mine_loss.py             # MineValueBudgetCELoss implementation
├── test_model.py            # Contrastive StO2 model with explicit change encoding branch
├── train_loso.py            # LOSO training and evaluation script
├── selected_blocks.xlsx     # ROI definition file used by DRG-SA
└── README.md
```

---

## Dataset Format

The dataset is expected to contain paired baseline and emotion StO2 maps stored in `.mat` files.

Expected directory structure:

```text
Experiment2-Six Emotions Matrix/
├── 0-anger/
│   ├── baseline/
│   │   └── 03_anger_B.mat
│   └── data/
│       └── 03_anger_D.mat
├── 1-disgust/
│   ├── baseline/
│   └── data/
├── 2-fear/
│   ├── baseline/
│   └── data/
├── 3-happiness/
│   ├── baseline/
│   └── data/
├── 4-sadness/
│   ├── baseline/
│   └── data/
└── 5-surprise/
    ├── baseline/
    └── data/
```

Each sample is loaded as:

```text
baseline_map, emotion_map, label
```

Both baseline and emotion maps are normalized jointly to `[0, 1]` to preserve relative baseline-to-emotion changes.

Default emotion mapping:

```python
EMOTION2IDX = {
    "anger": 0,
    "disgust": 1,
    "fear": 2,
    "happiness": 3,
    "sadness": 4,
    "surprise": 5,
}
```

---

## ROI File

The DRG-SA module requires an ROI definition file:

```text
selected_blocks.xlsx
```

Each sheet corresponds to one ROI. Multiple blocks in the same sheet are merged into one bounding box.

Supported column formats:

```text
row_start, row_end, col_start, col_end
```

or:

```text
UR_row, UR_col, width, height
```

The ROI file should be placed in the same directory as `backbone_DRGSA.py` unless the path is modified in the code.

---

## Installation

Create a Python environment and install the required packages:

```bash
pip install torch torchvision numpy scipy matplotlib tqdm openpyxl
```

The code was written with PyTorch and torchvision backbones. CUDA is recommended but not required.

---

## Training

Run leave-one-subject-out training:

```bash
python train_loso.py
```

Important settings can be modified in the `if __name__ == "__main__":` section of `train_loso.py`:

```python
root_dir = r"./Experiment2-Six Emotions Matrix_381"
model_name = "resnet34"

loso_train(
    root_dir=root_dir,
    save_root=f"./{model_name}_NTXent_DRGSA_CE_zdelta_epoch200_seed3407",
    mat_key="I",
    model_name=model_name,
    num_epochs=200,
    batch_size=4,
    lr=1e-4,
    temperature=0.07,
    lambda_contrast=1.0,
    lambda_cls=1.0,
    cls_loss_type="ce",
    mine_r=0.995,
    mine_use_soft_progress=True,
)
```

To use Mine loss, set:

```python
cls_loss_type="mine"
```

---

## Model Overview

The full model consists of four major components:

```text
Baseline StO2 map ──► Shared backbone ──► z_base
Emotion StO2 map  ──► Shared backbone ──► z_emo

Baseline + Emotion ──► Explicit Change Encoding Branch ──► z_change

z_delta = z_emo - z_base

Classifier input:
[z_base, z_emo, z_delta, z_change]
```

The training objective combines:

```text
L = lambda_contrast * L_NT-Xent + lambda_cls * L_cls
```

where `L_cls` can be standard cross-entropy or Mine loss.

---

## Evaluation

The training script uses leave-one-subject-out validation. For each fold, one subject is held out as the test subject, and all remaining subjects are used for training.

The final evaluation is based on the aggregated confusion matrix across all LOSO folds. The overall metrics include:

- ACC: overall accuracy,
- UAR: unweighted average recall,
- UF1: unweighted macro F1.

The final confusion matrix image is saved as:

```text
confusion_matrix_overall.png
```

---

## Notes

- This project is designed for small-sample StO2-based emotion recognition.
- The ROI-guided attention module uses physiological priors but does not enforce hard spatial masks.
- The explicit change branch is computed inside the model and remains part of an end-to-end training pipeline.
- Mine loss is implemented as a plug-in loss function and can be reused in other imbalanced classification tasks.

---

## License

For academic code release.
