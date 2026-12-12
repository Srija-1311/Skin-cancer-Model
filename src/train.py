"""Train EfficientNetB0 from class-organized image folders."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for directory in (args.train_dir, args.val_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {directory}")

    tf.keras.utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = tf.keras.utils.image_dataset_from_directory(
        args.train_dir, image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size, label_mode="categorical", seed=args.seed)
    class_names = train.class_names
    validation = tf.keras.utils.image_dataset_from_directory(
        args.val_dir, class_names=class_names,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size, label_mode="categorical", shuffle=False)

    # Derive balanced weights from files actually present in the training folders.
    counts = []
    for name in class_names:
        folder = args.train_dir / name
        count = sum(p.is_file() for p in folder.iterdir())
        if count == 0:
            raise ValueError(f"No training images found in {folder}")
        counts.append(count)
    labels = np.concatenate([np.full(n, i) for i, n in enumerate(counts)])
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=labels)
    class_weights = {i: float(w) for i, w in enumerate(weights)}

    train = train.prefetch(tf.data.AUTOTUNE)
    validation = validation.prefetch(tf.data.AUTOTUNE)
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet",
        input_shape=(args.image_size, args.image_size, 3))
    backbone.trainable = False
    inputs = tf.keras.Input((args.image_size, args.image_size, 3))
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.learning_rate),
        loss="categorical_crossentropy", metrics=["accuracy"])

    best_path = args.output_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_loss",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2,
                                             patience=2, min_lr=1e-7, verbose=1),
    ]
    history = model.fit(train, validation_data=validation, epochs=args.epochs,
                        class_weight=class_weights, callbacks=callbacks)
    model.save(args.output_dir / "final_model.keras")
    (args.output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8")
    (args.output_dir / "training_history.json").write_text(
        json.dumps({k: [float(v) for v in values]
                    for k, values in history.history.items()}, indent=2),
        encoding="utf-8")
    (args.output_dir / "class_weights.json").write_text(
        json.dumps({class_names[i]: class_weights[i] for i in range(len(class_names))},
                   indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, train_key, val_key, title in [
        (axes[0], "accuracy", "val_accuracy", "Accuracy"),
        (axes[1], "loss", "val_loss", "Loss"),
    ]:
        axis.plot(history.history[train_key], label="Train")
        axis.plot(history.history[val_key], label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Best checkpoint: {best_path}")
    print(f"Class order: {class_names}")


if __name__ == "__main__":
    main()
