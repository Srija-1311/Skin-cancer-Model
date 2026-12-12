"""Evaluate a saved model on a held-out directory-organized test set."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("artifacts/best_model.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("artifacts/class_names.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    for path in (args.test_dir, args.model, args.class_names):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")
    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    test = tf.keras.utils.image_dataset_from_directory(
        args.test_dir, class_names=class_names,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size, label_mode="int", shuffle=False)
    test = test.prefetch(tf.data.AUTOTUNE)
    model = tf.keras.models.load_model(args.model)
    y_true = np.concatenate([y.numpy() for _, y in test])
    probabilities = model.predict(test, verbose=1)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_true, y_pred, labels=np.arange(len(class_names)),
        target_names=class_names, output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class": {name: report[name] for name in class_names},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(9, 8))
    display.plot(ax=ax, xticks_rotation=45, colorbar=False, values_format="d")
    ax.set_title("Test-set confusion matrix")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))
    print(f"Evaluation files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
