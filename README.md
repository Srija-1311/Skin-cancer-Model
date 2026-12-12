# Skin Lesion Classification with EfficientNetB0

A TensorFlow/Keras image-classification project that explores transfer learning for classifying dermoscopic skin-lesion images into seven categories.

> **Research/learning project only.** This model is not a medical device and must not be used to diagnose skin cancer, guide treatment, or replace assessment by a qualified dermatologist.

## Overview

The notebook in this repository builds an image classifier using a pretrained **EfficientNetB0** feature extractor. The pretrained convolutional base is frozen, and a new classification layer is trained for seven lesion classes.

### Classes

The notebook uses these class labels:

| Label | Description |
|---|---|
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

## Model and training approach

The current implementation in `model.ipynb` includes:

- TensorFlow/Keras image loading and resizing to **224 × 224** pixels.
- **EfficientNetB0** initialized with ImageNet weights and configured without its original classification head.
- A frozen pretrained base, followed by Global Average Pooling, Dropout (0.3), and a seven-unit softmax output layer.
- Adam optimizer with a learning rate of `1e-4`.
- Categorical cross-entropy loss and accuracy as the configured training metric.
- Class weights calculated with scikit-learn's `compute_class_weight`.
- Training for up to 20 epochs.
- Training/validation accuracy and loss plots.
- A separate test-directory evaluation step and model export to `skin_cancer_efficientnet.h5`.

The notebook's recorded output shows 7,772 training images and 2,005 validation images being discovered. The committed notebook output is incomplete during training, so this repository does **not** currently publish a verified final test score.

## Repository contents

```text
Skin-cancer-Model/
└── model.ipynb
```

The notebook is the current source of truth for the implementation. Dataset files and trained model weights are not included in this repository.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Srija-1311/Skin-cancer-Model.git
cd Skin-cancer-Model
```

### 2. Create an environment and install dependencies

Use a Python version supported by your installed TensorFlow release.

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install the packages used by the notebook:

```bash
pip install tensorflow numpy scikit-learn matplotlib jupyter
```

### 3. Prepare the image dataset

The notebook expects separate training, validation, and test directories. Each split should contain one subdirectory per class, with images inside the corresponding class directory.

```text
dataset/
├── train/
│   ├── akiec/
│   ├── bcc/
│   ├── bkl/
│   ├── df/
│   ├── mel/
│   ├── nv/
│   └── vasc/
├── val/
│   └── [same seven class directories]
└── test/
    └── [same seven class directories]
```

Obtain the dataset from its original source and follow its terms of use. Do not commit the image dataset to this repository.

### 4. Update the dataset paths

The current notebook contains machine-specific Windows paths. Before running it, edit `train_dir`, `val_dir`, and `test_dir` in `model.ipynb` to point to your local dataset directories. Prefer relative paths or configuration variables when making the notebook portable.

### 5. Run the notebook

```bash
jupyter notebook model.ipynb
```

Run the cells in order. Training time depends on the available CPU/GPU and TensorFlow configuration.

## Evaluation and reproducibility notes

The notebook currently evaluates the model with test loss and accuracy. Before treating results as a reliable benchmark or comparing models, the experiment should be strengthened:

1. Confirm that train, validation, and test sets are disjoint at the patient/lesion level where identifiers permit; image-level random splitting can cause leakage when related images appear in multiple splits.
2. Derive class weights from the labels actually present in the training split, and verify that class-index ordering matches the directory loader.
3. Set and document random seeds and record the dataset split procedure.
4. Report per-class precision, recall, F1-score, macro-F1, a confusion matrix, and (where appropriate) ROC-AUC in addition to accuracy.
5. Select thresholds and tune hyperparameters using validation data only; keep the test set for final evaluation.
6. Save the final evaluation outputs and document the exact dataset version, environment, and training configuration.

Until those steps are completed and the resulting artifacts are committed, no final performance claim is made in this README.

## Limitations

- The current notebook uses absolute local Windows paths that must be changed by each user.
- The class-count dictionary is manually specified in the notebook; it should be checked against the actual training split.
- The recorded notebook output does not show a completed training run or final test metrics.
- Class imbalance can make overall accuracy misleading, so per-class metrics are important.
- Performance on a curated dataset does not establish clinical validity or generalization to real-world populations, cameras, skin tones, or clinical settings.

## Next improvements

- Make data paths configurable and add a reproducible train/validation/test split.
- Add patient/lesion-grouped splitting where metadata supports it.
- Add a dedicated evaluation script with per-class metrics and confusion-matrix export.
- Add training callbacks such as early stopping and best-checkpoint saving.
- Track experiments and document results from a complete, reproducible run.
- Add example predictions only after validating the pipeline and clearly labeling them as model outputs, not diagnoses.

## Disclaimer

This project is for educational and research purposes only. It is not intended for clinical use, diagnosis, screening, or treatment decisions. A model prediction is not a medical conclusion. Consult a qualified healthcare professional for medical concerns.
