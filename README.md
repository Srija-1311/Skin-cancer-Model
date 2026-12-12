# Skin Lesion Classification with EfficientNetB0

A TensorFlow/Keras image-classification project exploring transfer learning to classify dermoscopic skin-lesion images into seven categories.

> **Research/learning project only.** This model is not a medical device and must not be used to diagnose skin cancer, guide treatment, or replace assessment by a qualified dermatologist.

## Model

The implementation uses an ImageNet-pretrained **EfficientNetB0** backbone with its pretrained layers frozen, followed by Global Average Pooling, Dropout (0.3), and a seven-class softmax layer. Training uses Adam, categorical cross-entropy, and balanced class weights calculated from the training folders.

The seven class labels are:

| Label | Category |
|---|---|
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

## Repository structure

```text
.
├── model.ipynb          # Original exploratory notebook
├── src/
│   ├── prepare_data.py  # Lesion-grouped HAM10000 split preparation
│   ├── train.py         # Reproducible training entry point
│   └── evaluate.py      # Held-out test evaluation and reports
├── requirements.txt
└── .gitignore
```

Dataset files and generated model weights are intentionally not committed.

## Setup

Use a Python version supported by your TensorFlow installation.

```bash
git clone https://github.com/Srija-1311/Skin-cancer-Model.git
cd Skin-cancer-Model
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset layout

Prepare separate training, validation, and test directories. Each split must contain the same class subdirectories. The directory names determine the class labels and are sorted alphabetically by Keras.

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
│   └── [same seven class folders]
└── test/
    └── [same seven class folders]
```

Obtain the images from the dataset's original source and comply with its terms of use. Do not upload the dataset or private patient data to this repository.

## Prepare lesion-aware data splits

For HAM10000, use the metadata CSV containing `image_id`, `lesion_id`, and `dx`, along with the directory containing the source images:

```bash
python -m src.prepare_data --metadata path/to/HAM10000_metadata.csv --image-dir path/to/all_images --output-dir dataset/splits --seed 42
```

The script groups by `lesion_id` before splitting, so images from one lesion cannot cross train, validation, and test partitions. It uses stratified grouped folds to target approximately **64% train / 16% validation / 20% test**; exact ratios and class balance can vary because lesion groups must remain intact. It verifies that lesion IDs do not overlap, checks for missing files and missing classes, and writes `split_manifest.csv` and `split_summary.json`.

The script copies images into `dataset/splits/{train,val,test}/{class}/`. Inspect the summary and manifest before training. The split utility requires the metadata and images to be available locally; neither is stored in this repository.

## Train

Run from the repository root:

```bash
python -m src.train --train-dir dataset/splits/train --val-dir dataset/splits/val --epochs 20 --batch-size 16
```

Optional arguments include `--image-size`, `--learning-rate`, `--seed`, and `--output-dir`.

Training writes the best validation-loss checkpoint, final model, class-name mapping, class weights, training history, and training curves under `artifacts/`. The best checkpoint is `artifacts/best_model.keras`.

The training script calculates class weights from the actual class folders rather than relying on hard-coded counts. It also uses early stopping, learning-rate reduction, and best-checkpoint saving.

## Evaluate

After training, evaluate on a separate held-out test directory:

```bash
python -m src.evaluate --test-dir dataset/splits/test
```

Evaluation writes the accuracy, macro precision, macro recall, macro-F1, weighted-F1, per-class report, and confusion matrix under `artifacts/evaluation/`.

Do not use the test set for model selection or hyperparameter tuning. Keep it untouched until final evaluation.

## Original notebook

`model.ipynb` preserves the original experiment. It contains machine-specific absolute Windows dataset paths; edit those paths before running the notebook. The scripts under `src/` are the portable training/evaluation workflow for new experiments.

## Important evaluation and data limitations

- Verify that train, validation, and test partitions are independent at the patient/lesion level where identifiers allow. Image-level splitting can leak related lesion images across partitions.
- Confirm that the dataset split is representative and that all classes are present in each split.
- Accuracy alone can hide poor minority-class performance. Review macro-F1, per-class recall/precision, and the confusion matrix.
- The grouped split script uses lesion identifiers, not patient identifiers; use patient-level grouping as well if reliable patient IDs are available.
- The recorded notebook output does not establish a final test score. No performance claim is made here.
- Results on a curated dataset do not demonstrate generalization across populations, skin tones, imaging devices, or clinical settings.

## Future work

- Add patient-level grouping if reliable patient identifiers become available.
- Compare frozen-backbone training with carefully controlled fine-tuning.
- Add augmentation and experiment tracking, with all choices documented.
- Add automated tests for data loading, class mapping, and metric generation.
- Record reproducible final results only after a complete held-out evaluation.

## Disclaimer

This project is for educational and research purposes only. It is not intended for clinical use, diagnosis, screening, or treatment decisions. Model predictions are not medical conclusions. Consult a qualified healthcare professional for medical concerns.
