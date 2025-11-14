from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import yaml
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = [
    ".jpg",
    ".JPG",
    ".jpeg",
    ".JPEG",
    ".png",
    ".PNG",
    ".bmp",
    ".BMP",
    ".tif",
    ".TIF",
    ".tiff",
    ".TIFF",
    ".webp",
    ".WEBP",
]


@dataclass
class LabelBox:
    cls: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass
class PatchSample:
    image_path: Path
    bbox_xyxy: Tuple[int, int, int, int]
    cls: int


@dataclass
class BackgroundEntry:
    image_path: Path
    label_path: Path
    width: int
    height: int
    labels: List[LabelBox]
    rel_parent: Path
    stem: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate copy-paste augmentations for rare classes.")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/litter"), help="Root of cleaned YOLO dataset")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"], help="Split to augment")
    parser.add_argument("--per-class", type=int, default=15, help="Number of synthetic images to create per rare class")
    parser.add_argument("--rare-threshold", type=int, default=10, help="Classes with count <= threshold are treated as rare")
    parser.add_argument("--min-patches", type=int, default=1, help="Minimum patches per synthetic image")
    parser.add_argument("--max-patches", type=int, default=3, help="Maximum patches per synthetic image")
    parser.add_argument("--scale-range", type=float, nargs=2, default=(0.7, 1.3), help="Min/Max scale factors for pasted patches")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--clear-output", action="store_true", help="Remove previous copy-paste outputs before generating")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def find_image_for_label(label_path: Path, labels_root: Path, images_root: Path) -> Path | None:
    rel = label_path.relative_to(labels_root)
    stem = rel.stem
    parent = rel.parent
    for ext in IMAGE_EXTS:
        candidate = images_root / parent / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def read_label_file(label_path: Path) -> List[LabelBox]:
    labels: List[LabelBox] = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            labels.append(LabelBox(cls, xc, yc, w, h))
    return labels


def labels_to_patch_samples(
    label_files: Sequence[Path],
    labels_root: Path,
    images_root: Path,
) -> Tuple[List[BackgroundEntry], Dict[int, List[PatchSample]], Dict[int, int]]:
    patch_samples: Dict[int, List[PatchSample]] = {}
    class_counts: Dict[int, int] = {}
    backgrounds: List[BackgroundEntry] = []

    for label_path in tqdm(label_files, desc="Collecting patches"):
        image_path = find_image_for_label(label_path, labels_root, images_root)
        if image_path is None:
            continue
        labels = read_label_file(label_path)
        if not labels:
            continue
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception:
            continue
        entry = BackgroundEntry(
            image_path=image_path,
            label_path=label_path,
            width=width,
            height=height,
            labels=labels,
            rel_parent=label_path.relative_to(labels_root).parent,
            stem=label_path.stem,
        )
        backgrounds.append(entry)

        for lb in labels:
            x1 = max(0, int((lb.x_center - lb.width / 2) * width))
            y1 = max(0, int((lb.y_center - lb.height / 2) * height))
            x2 = min(width, int((lb.x_center + lb.width / 2) * width))
            y2 = min(height, int((lb.y_center + lb.height / 2) * height))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            patch_samples.setdefault(lb.cls, []).append(PatchSample(image_path, (x1, y1, x2, y2), lb.cls))
            class_counts[lb.cls] = class_counts.get(lb.cls, 0) + 1

    return backgrounds, patch_samples, class_counts


def paste_patch(
    bg_img: Image.Image,
    bg_width: int,
    bg_height: int,
    patch_sample: PatchSample,
    scale_range: Tuple[float, float],
    rng: random.Random,
) -> Tuple[Image.Image, Tuple[int, float, float, float, float]] | None:
    try:
        with Image.open(patch_sample.image_path) as src:
            patch = src.crop(patch_sample.bbox_xyxy).convert("RGB")
    except Exception:
        return None
    if patch.width < 2 or patch.height < 2:
        return None
    min_scale, max_scale = sorted(scale_range)
    scale = rng.uniform(min_scale, max_scale)
    new_w = max(2, int(patch.width * scale))
    new_h = max(2, int(patch.height * scale))
    patch = patch.resize((new_w, new_h), Image.BILINEAR)
    max_x = bg_width - new_w
    max_y = bg_height - new_h
    if max_x <= 0 or max_y <= 0:
        return None
    x = rng.randint(0, max_x)
    y = rng.randint(0, max_y)
    bg_img.paste(patch, (x, y))
    x_center = (x + new_w / 2) / bg_width
    y_center = (y + new_h / 2) / bg_height
    w_norm = new_w / bg_width
    h_norm = new_h / bg_height
    return bg_img, (patch_sample.cls, x_center, y_center, w_norm, h_norm)


def write_label(dest: Path, labels: Sequence[Tuple[int, float, float, float, float]]) -> None:
    ensure_dir(dest.parent)
    with dest.open("w", encoding="utf-8") as f:
        for cls, xc, yc, w, h in labels:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    dataset_root = args.dataset_root
    data_yaml = dataset_root / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"Missing data.yaml at {data_yaml}")
    with data_yaml.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    names_cfg = data_cfg.get("names")
    if isinstance(names_cfg, dict):
        class_names = [names_cfg[i] for i in sorted(names_cfg.keys(), key=int)]
    else:
        class_names = list(names_cfg)
    num_classes = len(class_names)

    images_dir = dataset_root / "images" / args.split
    labels_dir = dataset_root / "labels" / args.split
    if not labels_dir.exists():
        raise SystemExit(f"Labels directory not found: {labels_dir}")

    label_files = sorted(labels_dir.rglob("*.txt"))
    if not label_files:
        raise SystemExit(f"No label files found in {labels_dir}")

    backgrounds, patch_samples, class_counts = labels_to_patch_samples(label_files, labels_dir, images_dir)
    if not backgrounds:
        raise SystemExit("No valid backgrounds loaded for augmentation.")

    rare_class_ids = [cls for cls in range(num_classes) if class_counts.get(cls, 0) <= args.rare_threshold]
    rare_class_ids = [cls for cls in rare_class_ids if patch_samples.get(cls)]
    if not rare_class_ids:
        print("No rare classes meeting threshold. Nothing to do.")
        return

    aug_images_dir = dataset_root / "images" / f"{args.split}_cp"
    aug_labels_dir = dataset_root / "labels" / f"{args.split}_cp"
    if args.clear_output:
        shutil.rmtree(aug_images_dir, ignore_errors=True)
        shutil.rmtree(aug_labels_dir, ignore_errors=True)
    ensure_dir(aug_images_dir)
    ensure_dir(aug_labels_dir)

    created_paths: List[Path] = []
    per_class_created: Dict[int, int] = {cls: 0 for cls in rare_class_ids}

    min_patches = max(1, args.min_patches)
    max_patches = max(min_patches, args.max_patches)

    for cls in rare_class_ids:
        target = min(args.per_class, len(patch_samples[cls]) * max_patches)
        if target == 0:
            continue
        attempts = 0
        while per_class_created[cls] < target and attempts < target * 4:
            attempts += 1
            bg_entry = rng.choice(backgrounds)
            try:
                bg_img = Image.open(bg_entry.image_path).convert("RGB")
            except Exception:
                continue
            bg_labels = [(lb.cls, lb.x_center, lb.y_center, lb.width, lb.height) for lb in bg_entry.labels]
            patches_this_image = rng.randint(min_patches, max_patches)
            new_labels = []
            success = False
            for _ in range(patches_this_image):
                patch_sample = rng.choice(patch_samples[cls])
                placed = paste_patch(bg_img, bg_entry.width, bg_entry.height, patch_sample, tuple(args.scale_range), rng)
                if placed is None:
                    continue
                success = True
                _, new_label = placed
                new_labels.append(new_label)
            if not success:
                continue
            all_labels = bg_labels + new_labels
            rel_parent = bg_entry.rel_parent
            new_name = f"{bg_entry.stem}_cp_{cls}_{per_class_created[cls]:03d}"
            dest_img = aug_images_dir / rel_parent / f"{new_name}.jpg"
            dest_label = aug_labels_dir / rel_parent / f"{new_name}.txt"
            ensure_dir(dest_img.parent)
            bg_img.save(dest_img)
            write_label(dest_label, all_labels)
            created_paths.append(dest_img)
            per_class_created[cls] += 1
            bg_img.close()

    if not created_paths:
        print("No copy-paste images were created.")
        return

    train_list_path = dataset_root / f"{args.split}_with_copypaste.txt"
    base_list_path = dataset_root / f"{args.split}_files.txt"
    base_entries: List[str] = []
    if base_list_path.exists():
        with base_list_path.open("r", encoding="utf-8") as f:
            base_entries = [line.strip() for line in f if line.strip()]
    else:
        for img_path in images_dir.rglob("*"):
            if img_path.suffix.lower() in [ext.lower() for ext in IMAGE_EXTS]:
                base_entries.append(format_path(img_path.resolve()))
    cp_entries = [format_path(path.resolve()) for path in created_paths]
    with train_list_path.open("w", encoding="utf-8") as f:
        for entry in base_entries + cp_entries:
            f.write(entry + "\n")

    summary = {
        "rare_classes": {class_names[cls]: int(class_counts.get(cls, 0)) for cls in rare_class_ids},
        "created_images": len(created_paths),
        "created_per_class": {class_names[cls]: per_class_created[cls] for cls in rare_class_ids},
        "output_images_dir": format_path(aug_images_dir.resolve()),
        "output_labels_dir": format_path(aug_labels_dir.resolve()),
        "train_with_copypaste_list": format_path(train_list_path.resolve()),
    }
    summary_path = dataset_root / "copy_paste_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Generated {len(created_paths)} copy-paste images. Summary saved to {summary_path}")

if __name__ == "__main__":
     main()
