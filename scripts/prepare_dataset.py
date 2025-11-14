from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency 'iterative-stratification'. Install with `pip install iterative-stratification`."
    ) from exc


@dataclass
class ImageInfo:
    path: Path
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean dataset and convert to YOLO format.")
    parser.add_argument("--csv", type=Path, default=Path("meta_df.csv"), help="Path to meta_df.csv")
    parser.add_argument("--images-root", type=Path, default=Path("data"), help="Root folder containing image batches")
    parser.add_argument("--output-root", type=Path, default=Path("datasets/litter"), help="Output root for YOLO-ready dataset")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Val split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio (rest)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    parser.add_argument(
        "--rare-threshold",
        type=int,
        default=10,
        help="Images containing a class with <= threshold instances will be oversampled in train list",
    )
    parser.add_argument(
        "--oversample-factor",
        type=int,
        default=3,
        help="How many times to repeat rare-class images inside oversampled train list",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def scan_images(image_rel_paths: Sequence[str], images_root: Path) -> Tuple[Dict[str, ImageInfo], List[str], List[str]]:
    valid: Dict[str, ImageInfo] = {}
    missing: List[str] = []
    corrupt: List[str] = []

    for rel in tqdm(image_rel_paths, desc="Scanning images"):
        abs_path = images_root / rel
        if not abs_path.is_file():
            missing.append(rel)
            continue
        try:
            with Image.open(abs_path) as img:
                img.verify()
            with Image.open(abs_path) as img:
                width, height = img.size
        except (UnidentifiedImageError, OSError) as exc:
            corrupt.append(rel)
            print(f"[WARN] Could not open {rel}: {exc}")
            continue
        valid[rel] = ImageInfo(path=abs_path, width=width, height=height)
    return valid, missing, corrupt


def _is_invalid_value(value: float) -> bool:
    try:
        return value is None or math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def clamp_bbox(x: float, y: float, w: float, h: float, im_width: int, im_height: int) -> Tuple[float, float, float, float] | None:
    if any(_is_invalid_value(v) for v in (x, y, w, h)):
        return None
    if w <= 0 or h <= 0:
        return None
    x = max(0.0, min(float(x), im_width))
    y = max(0.0, min(float(y), im_height))
    if x >= im_width or y >= im_height:
        return None
    x2 = min(float(im_width), x + w)
    y2 = min(float(im_height), y + h)
    w_new = x2 - x
    h_new = y2 - y
    if w_new <= 0 or h_new <= 0:
        return None
    return x, y, w_new, h_new


def load_and_clean_annotations(csv_path: Path, image_info: Dict[str, ImageInfo]) -> Tuple[pd.DataFrame, int]:
    df = pd.read_csv(csv_path)
    required_cols = {
        "img_id",
        "img_width",
        "img_height",
        "img_file",
        "cat_id",
        "cat_name",
        "x",
        "y",
        "width",
        "height",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV missing columns: {missing_cols}")

    df = df[df["img_file"].isin(image_info.keys())].copy()
    df.reset_index(drop=True, inplace=True)

    cleaned_rows = []
    dropped = 0
    for row in df.to_dict("records"):
        rel = row["img_file"]
        info = image_info[rel]
        bbox = clamp_bbox(row["x"], row["y"], row["width"], row["height"], info.width, info.height)
        if bbox is None:
            dropped += 1
            continue
        x, y, w, h = bbox
        row.update({"x": x, "y": y, "width": w, "height": h, "img_width": info.width, "img_height": info.height})
        cleaned_rows.append(row)
    cleaned_df = pd.DataFrame(cleaned_rows)
    print(f"Dropped {dropped} degenerate boxes. Remaining annotations: {len(cleaned_df)}")
    return cleaned_df, dropped


def build_class_mappings(df: pd.DataFrame) -> Tuple[Dict[int, int], List[str]]:
    cat_rows = df[["cat_id", "cat_name"]].drop_duplicates().sort_values("cat_id")
    cat_id_to_idx = {int(cid): idx for idx, cid in enumerate(cat_rows["cat_id"].tolist())}
    idx_to_name = [None] * len(cat_rows)
    for cid, name in cat_rows.to_records(index=False):
        idx = cat_id_to_idx[int(cid)]
        idx_to_name[idx] = str(name)
    return cat_id_to_idx, idx_to_name


def stratified_split(
    images: Sequence[str],
    labels_per_image: Dict[str, Sequence[int]],
    num_classes: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    rng = np.random.default_rng(seed)
    X = np.zeros((len(images), 1), dtype=float)
    Y = np.zeros((len(images), num_classes), dtype=int)
    for i, img in enumerate(images):
        for cls in labels_per_image[img]:
            Y[i, cls] = 1
    
    # First split: separate test set
    splitter1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    temp_idx, test_idx = next(splitter1.split(X, Y))
    
    # Second split: train/val from remaining
    X_temp = X[temp_idx]
    Y_temp = Y[temp_idx]
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    splitter2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_size_adjusted, random_state=seed)
    train_idx_temp, val_idx_temp = next(splitter2.split(X_temp, Y_temp))
    
    train_imgs = [images[temp_idx[i]] for i in train_idx_temp]
    val_imgs = [images[temp_idx[i]] for i in val_idx_temp]
    test_imgs = [images[i] for i in test_idx]
    
    rng.shuffle(train_imgs)
    rng.shuffle(val_imgs)
    rng.shuffle(test_imgs)
    return train_imgs, val_imgs, test_imgs


def normalize_bbox(row: pd.Series) -> Tuple[float, float, float, float]:
    x = row["x"]
    y = row["y"]
    w = row["width"]
    h = row["height"]
    W = row["img_width"]
    H = row["img_height"]
    x_center = (x + w / 2.0) / W
    y_center = (y + h / 2.0) / H
    w_norm = w / W
    h_norm = h / H
    return x_center, y_center, w_norm, h_norm


def format_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def write_label_file(dest: Path, annotations: List[Tuple[int, float, float, float, float]]) -> None:
    ensure_dir(dest.parent)
    with dest.open("w", encoding="utf-8") as f:
        for cls, xc, yc, w, h in annotations:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def copy_image(src: Path, dest: Path) -> None:
    ensure_dir(dest.parent)
    shutil.copy2(src, dest)


def build_split_directories(
    split_images: Sequence[str],
    df: pd.DataFrame,
    class_map: Dict[int, int],
    images_root: Path,
    images_dest_root: Path,
    labels_dest_root: Path,
) -> List[str]:
    grouped = df.groupby("img_file")
    exported: List[str] = []

    for rel in tqdm(split_images, desc=f"Copying to {images_dest_root.name}"):
        if rel not in grouped.groups:
            continue  # image might have zero boxes after cleaning
        rows = grouped.get_group(rel)
        annotations: List[Tuple[int, float, float, float, float]] = []
        for _, row in rows.iterrows():
            cls_idx = class_map[int(row["cat_id"])]
            xc, yc, w, h = normalize_bbox(row)
            if min(w, h) <= 0:
                continue
            annotations.append((cls_idx, xc, yc, w, h))
        if not annotations:
            continue  # skip images without boxes
        src_path = images_root / rel
        dest_img = images_dest_root / rel
        copy_image(src_path, dest_img)
        dest_label = labels_dest_root / (Path(rel).with_suffix(".txt"))
        write_label_file(dest_label, annotations)
        exported.append(rel)

    return exported


def save_yaml_proper(yaml_path: Path, train_path: Path, val_path: Path, test_path: Path, class_names: List[str]) -> None:
    ensure_dir(yaml_path.parent)
    train_str = format_path(train_path)
    val_str = format_path(val_path)
    test_str = format_path(test_path)
    lines = [f"train: {train_str}\n", f"val: {val_str}\n", f"test: {test_str}\n", "names:\n"]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}\n")
    with yaml_path.open("w", encoding="utf-8") as f:
        f.writelines(lines)


def write_image_list(file_path: Path, rel_paths: Sequence[str], images_split_root: Path) -> List[str]:
    ensure_dir(file_path.parent)
    entries: List[str] = []
    for rel in rel_paths:
        img_path = (images_split_root / rel)
        if img_path.is_file():
            entries.append(format_path(img_path.resolve()))
    with file_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(entry + "\n")
    return entries


def write_oversample_list(
    file_path: Path,
    rel_paths: Sequence[str],
    images_split_root: Path,
    labels_per_image: Dict[str, Sequence[int]],
    rare_class_ids: Sequence[int],
    factor: int,
) -> None:
    if factor <= 1 or not rare_class_ids:
        return
    ensure_dir(file_path.parent)
    rare_set = set(rare_class_ids)
    with file_path.open("w", encoding="utf-8") as f:
        for rel in rel_paths:
            img_path = images_split_root / rel
            if not img_path.is_file():
                continue
            entry = format_path(img_path.resolve())
            f.write(entry + "\n")
            if any(cls in rare_set for cls in labels_per_image.get(rel, [])):
                for _ in range(factor - 1):
                    f.write(entry + "\n")


if __name__ == "__main__":
    args = parse_args()

    ensure_dir(args.output_root)
    images_root = args.images_root

    print("Loading annotations...")
    raw_df = pd.read_csv(args.csv)
    image_rel_paths = sorted(raw_df["img_file"].unique())

    valid_images, missing_images, corrupt_images = scan_images(image_rel_paths, images_root)
    if not valid_images:
        raise SystemExit("No valid images found after scanning.")

    print(f"Valid images: {len(valid_images)} | Missing: {len(missing_images)} | Corrupt: {len(corrupt_images)}")

    cleaned_df, dropped_boxes = load_and_clean_annotations(args.csv, valid_images)
    images_with_boxes = cleaned_df.groupby("img_file").size()
    cleaned_df = cleaned_df[cleaned_df["img_file"].isin(images_with_boxes[images_with_boxes > 0].index)].copy()

    class_map, class_names = build_class_mappings(cleaned_df)
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes after cleaning.")

    labels_per_image: Dict[str, set[int]] = defaultdict(set)
    class_counts_idx: Counter = Counter()
    for _, row in cleaned_df.iterrows():
        cls_idx = class_map[int(row["cat_id"])]
        labels_per_image[row["img_file"]].add(cls_idx)
        class_counts_idx[cls_idx] += 1

    images_sorted = sorted(labels_per_image.keys())
    train_imgs, val_imgs, test_imgs = stratified_split(
        images_sorted, labels_per_image, num_classes, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )
    print(f"Train images: {len(train_imgs)} | Val images: {len(val_imgs)} | Test images: {len(test_imgs)}")

    out_images = args.output_root / "images"
    out_labels = args.output_root / "labels"
    for split in ["train", "val", "test"]:
        ensure_dir(out_images / split)
        ensure_dir(out_labels / split)

    exported_train = build_split_directories(
        train_imgs,
        cleaned_df,
        class_map,
        images_root,
        out_images / "train",
        out_labels / "train",
    )
    exported_val = build_split_directories(
        val_imgs,
        cleaned_df,
        class_map,
        images_root,
        out_images / "val",
        out_labels / "val",
    )
    exported_test = build_split_directories(
        test_imgs,
        cleaned_df,
        class_map,
        images_root,
        out_images / "test",
        out_labels / "test",
    )

    yaml_path = args.output_root / "data.yaml"
    save_yaml_proper(yaml_path, out_images / "train", out_images / "val", out_images / "test", class_names)

    train_list_path = args.output_root / "train_files.txt"
    val_list_path = args.output_root / "val_files.txt"
    test_list_path = args.output_root / "test_files.txt"
    write_image_list(train_list_path, exported_train, out_images / "train")
    write_image_list(val_list_path, exported_val, out_images / "val")
    write_image_list(test_list_path, exported_test, out_images / "test")

    rare_class_ids = [cls for cls, count in class_counts_idx.items() if count <= args.rare_threshold]
    write_oversample_list(
        args.output_root / "train_oversample.txt",
        exported_train,
        out_images / "train",
        labels_per_image,
        rare_class_ids,
        args.oversample_factor,
    )

    class_distribution = {class_names[idx]: int(class_counts_idx.get(idx, 0)) for idx in range(num_classes)}
    objects_per_image_series = cleaned_df.groupby("img_file").size()
    objects_per_image = objects_per_image_series.to_list()
    rare_classes = {class_names[idx]: int(class_counts_idx.get(idx, 0)) for idx in rare_class_ids}
    objects_stats = (
        {
            "mean": float(np.mean(objects_per_image)),
            "median": float(np.median(objects_per_image)),
            "max": int(np.max(objects_per_image)),
        }
        if objects_per_image
        else {"mean": 0.0, "median": 0.0, "max": 0}
    )

    meta = {
        "num_images_before": len(image_rel_paths),
        "num_images_after_clean": len(exported_train) + len(exported_val) + len(exported_test),
        "num_train_images": len(exported_train),
        "num_val_images": len(exported_val),
        "num_test_images": len(exported_test),
        "num_annotations_after_clean": int(len(cleaned_df)),
        "dropped_boxes_during_clean": int(dropped_boxes),
        "num_missing_images": len(missing_images),
        "num_corrupt_images": len(corrupt_images),
        "missing_image_ratio": (len(missing_images) / len(image_rel_paths)) if image_rel_paths else 0.0,
        "class_distribution": class_distribution,
        "objects_per_image_stats": objects_stats,
        "rare_classes_threshold": args.rare_threshold,
        "rare_classes": rare_classes,
        "train_list_file": format_path(train_list_path.resolve()),
        "val_list_file": format_path(val_list_path.resolve()),
        "train_oversample_file": format_path((args.output_root / "train_oversample.txt").resolve()),
    }
    meta_path = args.output_root / "clean_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote dataset to {args.output_root} and metadata to {meta_path}")
