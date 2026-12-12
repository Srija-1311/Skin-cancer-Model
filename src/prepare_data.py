"""Create lesion-grouped train/validation/test folders from HAM10000 metadata.

Expected metadata columns: image_id, lesion_id, dx.
Images are searched recursively under --image-dir by image_id stem.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True,
                        help="HAM10000 metadata CSV")
    parser.add_argument("--image-dir", type=Path, required=True,
                        help="Directory containing the source images (searched recursively)")
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the output directory if it already exists")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.metadata.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {args.metadata}")
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")

    frame = pd.read_csv(args.metadata)
    required = {"image_id", "lesion_id", "dx"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing_columns)}")

    frame = frame.dropna(subset=["image_id", "lesion_id", "dx"]).copy()
    frame["image_id"] = frame["image_id"].astype(str)
    frame["lesion_id"] = frame["lesion_id"].astype(str)
    frame["dx"] = frame["dx"].astype(str)
    if frame["image_id"].duplicated().any():
        duplicates = frame.loc[frame["image_id"].duplicated(), "image_id"].tolist()
        raise ValueError(f"Duplicate image_id values in metadata, e.g. {duplicates[:5]}")

    inconsistent = frame.groupby("lesion_id")["dx"].nunique()
    inconsistent = inconsistent[inconsistent > 1]
    if not inconsistent.empty:
        raise ValueError(
            "Some lesion_id groups contain multiple diagnosis labels; resolve these " 
            f"metadata inconsistencies before splitting. Examples: {inconsistent.index[:5].tolist()}"
        )

    # Build a stem-to-path index. Duplicate stems are ambiguous and must be resolved.
    image_index = {}
    ambiguous = set()
    for path in args.image_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in image_index:
                ambiguous.add(path.stem)
            else:
                image_index[path.stem] = path
    if ambiguous:
        raise ValueError(f"Duplicate image filenames found, e.g. {sorted(ambiguous)[:5]}")

    frame["source_path"] = frame["image_id"].map(
        lambda image_id: str(image_index[image_id]) if image_id in image_index else None
    )
    missing_images = frame.loc[frame["source_path"].isna(), "image_id"].tolist()
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} metadata images were not found. "
            f"Examples: {missing_images[:10]}"
        )

    # First reserve one of five grouped folds for test (~20%).
    test_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    remaining_idx, test_idx = next(
        test_splitter.split(frame, frame["dx"], groups=frame["lesion_id"])
    )
    remaining = frame.iloc[remaining_idx].copy().reset_index(drop=True)

    # Split the remaining ~80% into five grouped folds; reserve one for validation (~16% overall).
    val_splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=args.seed
    )
    train_rel_idx, val_rel_idx = next(
        val_splitter.split(remaining, remaining["dx"], groups=remaining["lesion_id"])
    )
    train = remaining.iloc[train_rel_idx].copy()
    validation = remaining.iloc[val_rel_idx].copy()
    test = frame.iloc[test_idx].copy()

    partitions = {"train": train, "val": validation, "test": test}
    group_sets = {
        name: set(part["lesion_id"]) for name, part in partitions.items()
    }
    names = list(group_sets)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                raise RuntimeError(f"Lesion leakage between {left} and {right}: {len(overlap)} groups")

    # Make sure each partition has all labels. Stratification is approximate under
    # group constraints, so fail clearly rather than silently making an incomplete split.
    all_classes = set(frame["dx"].unique())
    for name, part in partitions.items():
        absent = all_classes - set(part["dx"].unique())
        if absent:
            raise RuntimeError(
                f"Split '{name}' is missing classes {sorted(absent)}. "
                "Try another --seed or inspect the number of lesion groups per class."
            )

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir} already exists. Choose another --output-dir "
                "or pass --overwrite to replace it."
            )
        shutil.rmtree(args.output_dir)

    for split_name, part in partitions.items():
        for row in part.itertuples(index=False):
            source = Path(row.source_path)
            destination = args.output_dir / split_name / row.dx / f"{row.image_id}{source.suffix.lower()}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row.source_path, destination)

    manifest_parts = []
    summary = {}
    for split_name, part in partitions.items():
        subset = part[["image_id", "lesion_id", "dx"]].copy()
        subset["split"] = split_name
        manifest_parts.append(subset)
        summary[split_name] = {
            "images": int(len(part)),
            "lesions": int(part["lesion_id"].nunique()),
            "class_counts": {
                str(key): int(value)
                for key, value in part["dx"].value_counts().sort_index().items()
            },
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(manifest_parts, ignore_index=True).to_csv(
        args.output_dir / "split_manifest.csv", index=False
    )
    (args.output_dir / "split_summary.json").write_text(
        json.dumps({
            "seed": args.seed,
            "method": "StratifiedGroupKFold grouped by lesion_id",
            "note": "Approximate proportions; groups are kept intact.",
            "splits": summary,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved split images, manifest and summary under {args.output_dir}")


if __name__ == "__main__":
    main()
