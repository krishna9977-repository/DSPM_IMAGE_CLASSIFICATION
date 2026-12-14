# Multi-Class Skin Lesion Classification with Transfer Learning

Classifying dermoscopic skin images into **8 lesion categories** by fine-tuning and comparing **5 pretrained computer vision models** (CNNs and Vision Transformers) in PyTorch.

> **Note:** This is an educational project. It is not a medical diagnostic tool.

## Overview

Skin lesion datasets are highly imbalanced: common benign moles vastly outnumber rare lesion types. This project:

- Fine-tunes five pretrained architectures on **25,300+ labeled images**
- Handles severe class imbalance (the largest class has **~54×** as many images as the smallest)
- Compares models on **macro F1**, which weighs every class equally, not just accuracy
- Analyzes errors per class to see where the best model struggles

## Dataset

ISIC dermoscopic image dataset with 8 diagnostic classes: <!-- Add the dataset source link here, e.g. ISIC 2019 Challenge -->

| Code | Lesion type | Training images |
|---|---|---|
| NV | Melanocytic nevus (mole) | 10,302 |
| MEL | Melanoma | 3,618 |
| BCC | Basal cell carcinoma | 2,658 |
| BKL | Benign keratosis | 2,099 |
| AK | Actinic keratosis | 694 |
| SCC | Squamous cell carcinoma | 502 |
| VASC | Vascular lesion | 202 |
| DF | Dermatofibroma | 191 |

**Split:** stratified 80/10/10, giving 20,266 train, 2,533 validation and 2,534 test images. The images are not included in this repository.

## Approach

1. **Preprocessing:** resize to 224×224 and normalize with ImageNet statistics.
2. **Augmentation (training only):** random horizontal and vertical flips, ±20° rotation, and color jitter.
3. **Class imbalance:** `WeightedRandomSampler` with inverse-frequency weights, so each training batch is roughly balanced across classes.
4. **Models (via `timm`, ImageNet-pretrained):** EfficientNetV2-S, EfficientNet-B3, ConvNeXt-Tiny, Swin-Tiny and ViT-B/16.
5. **Training:** AdamW (lr 2e-4), batch size 32, 6 epochs per model. The checkpoint with the best **validation macro F1** is kept.
6. **Evaluation:** a single run on the held-out test set, with accuracy, macro F1, a per-class report and a confusion matrix.

## Results

| Model | Test accuracy | Test macro F1 |
|---|---|---|
| **EfficientNetV2-S** | **79.7%** | **0.747** |
| EfficientNet-B3 | 80.0% | 0.733 |
| Swin-Tiny | 73.6% | 0.697 |
| ConvNeXt-Tiny | 69.9% | 0.609 |
| ViT-B/16 | 66.7% | 0.557 |

**EfficientNetV2-S** was selected as the best model because it had the highest macro F1. EfficientNet-B3 had slightly higher accuracy but performed worse on the rare classes.

![Macro F1 comparison](images/comparision.webp)

### Per-class performance (EfficientNetV2-S)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| NV | 0.90 | 0.84 | 0.87 |
| VASC | 0.79 | 0.92 | 0.85 |
| BCC | 0.75 | 0.90 | 0.81 |
| BKL | 0.72 | 0.73 | 0.72 |
| DF | 0.69 | 0.75 | 0.72 |
| SCC | 0.63 | 0.73 | 0.68 |
| MEL | 0.67 | 0.67 | 0.67 |
| AK | 0.68 | 0.62 | 0.65 |

![Confusion matrix](images/confusion_matrix_efficientnet_v2_s.webp)

### Key findings

- **The EfficientNet models performed best** in this short training budget. The transformer-based ViT-B/16 lagged behind, which is expected since ViTs usually need more data or more epochs to fine-tune well.
- **Weighted sampling helped the rare classes.** VASC and DF, with only about 200 training images each, still reached F1 scores of 0.85 and 0.72.
- **Melanoma vs. mole is the hardest distinction.** 82 melanomas were predicted as moles (NV), and 118 moles were predicted as melanoma. These two classes look visually similar, and this is the most important error to reduce in a real screening setting.

![Validation F1 by epoch](images/validation_f1_curves.webp)

## Repository structure

```
├── skin_lesion_classification.ipynb   # full pipeline: data, training, evaluation, predictions
├── images/                            # result charts used in this README
└── README.md
```

## How to run

1. Open the notebook in **Google Colab** with a GPU runtime.
2. Put the dataset in Google Drive with one folder per class (`AK/`, `BCC/`, …), and update `dataset_path` and `save_dir` in the setup cell.
3. Run all cells. The notebook installs `timm` automatically. Model weights, classification reports and confusion matrices are saved to `save_dir`.

**Libraries:** PyTorch, torchvision, timm, scikit-learn, pandas, NumPy, Matplotlib, seaborn
## Dataset

ISIC dermoscopic image dataset with 25,300+ images across 8 diagnostic
classes. The images are not included in this repository due to their size.

- **Original source:** [(https://www.kaggle.com/datasets/salviohexia/isic-2019-skin-lesion-images-for-classification)]
- **Available on request:** if you'd like the exact folder setup used in
  this project, contact me at krishna.g.shete@gmail.com or via
  [LinkedIn](https://www.linkedin.com/in/krishnashete).

Expected folder structure: one folder per class
(AK/, BCC/, BKL/, DF/, MEL/, NV/, SCC/, VASC/).

## Limitations and next steps

- Each model trained for only 6 epochs. Longer training with a learning-rate schedule would likely improve all models, especially the transformers.
- Use test-time augmentation and ensemble the two EfficientNet models.
- Add Grad-CAM visualizations to show which image regions drive each prediction.
- Tune the decision threshold to raise melanoma recall, since missing a melanoma costs more than a false alarm.
