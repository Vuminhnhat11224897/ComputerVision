"""
Evaluate trained YOLO model on test set and generate comprehensive metrics report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit("Missing 'ultralytics' package. Install via `pip install ultralytics`.") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model on test set")
    parser.add_argument("--model", type=Path, required=True, help="Path to trained model (.pt file)")
    parser.add_argument("--data", type=Path, default=Path("datasets/litter/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--metadata", type=Path, default=Path("datasets/litter/clean_metadata.json"), 
                       help="Path to clean_metadata.json for rare class info")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate (test/val)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for evaluation")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device (e.g. 0) or cpu")
    parser.add_argument("--conf-thres", type=float, default=0.001, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.6, help="IoU threshold for NMS")
    parser.add_argument("--output", type=Path, default=Path("test_results.json"), help="Output JSON file for results")
    parser.add_argument("--rare-threshold", type=int, default=10, help="Threshold to identify rare classes")
    return parser.parse_args()


def extract_metrics(model: YOLO) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Extract mAP50, mAP50-95, and size-based metrics from validator."""
    trainer = getattr(model, "trainer", None)
    validator = getattr(trainer, "validator", None) if trainer else None
    metrics = getattr(validator, "metrics", None) if validator else None
    
    if not metrics:
        return None, None, None, None, None
    
    box_metrics = getattr(metrics, "box", None)
    map50 = float(box_metrics.map50) if box_metrics and hasattr(box_metrics, "map50") else None
    map5095 = float(box_metrics.map) if box_metrics and hasattr(box_metrics, "map") else None
    
    maps = getattr(box_metrics, "maps", None) if box_metrics else None
    small = float(maps[0]) if maps is not None and len(maps) > 0 else None
    medium = float(maps[1]) if maps is not None and len(maps) > 1 else None
    large = float(maps[2]) if maps is not None and len(maps) > 2 else None
    
    return map50, map5095, small, medium, large


def fetch_per_class_map(model: YOLO, class_names: Sequence[str]) -> Dict[str, float]:
    """Fetch per-class AP50 from validator results."""
    trainer = getattr(model, "trainer", None)
    validator = getattr(trainer, "validator", None) if trainer else None
    metrics = getattr(validator, "metrics", None) if validator else None
    
    per_class: Dict[str, float] = {}
    if not metrics:
        return per_class
    
    # Try to get class_result - it might be a method or attribute depending on version
    class_result = None
    if hasattr(metrics, "class_result"):
        class_result_attr = getattr(metrics, "class_result")
        # Check if it's a method (callable) or direct attribute
        if callable(class_result_attr):
            try:
                class_result = class_result_attr()
            except Exception:
                pass
        else:
            class_result = class_result_attr
    
    if class_result is None or not hasattr(class_result, "__iter__"):
        return per_class
    
    for row in class_result:
        try:
            class_idx = int(row[0])
            ap50 = float(row[3]) if len(row) > 3 else float(row[2])
            if class_idx < len(class_names):
                name = class_names[class_idx]
                per_class[name] = ap50
        except (ValueError, IndexError, TypeError):
            continue
    
    return per_class


def load_metadata(metadata_path: Path) -> Tuple[List[str], List[str]]:
    """Load class names and rare classes from metadata."""
    if not metadata_path.exists():
        return [], []
    
    with metadata_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    
    class_names = list(meta.get("class_distribution", {}).keys())
    rare_classes = list(meta.get("rare_classes", {}).keys())
    
    return class_names, rare_classes


def format_metric(name: str, value: Optional[float], unit: str = "%") -> str:
    """Format metric with color indicator."""
    if value is None:
        return f"  {name}: N/A"
    return f"  {name}: {value*100:.2f}{unit}"


def main():
    args = parse_args()
    
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")
    
    if not args.data.exists():
        raise FileNotFoundError(f"Data YAML not found: {args.data}")
    
    print(f"Loading model from {args.model}...")
    model = YOLO(str(args.model))
    
    print(f"Loading metadata from {args.metadata}...")
    class_names, rare_classes = load_metadata(args.metadata)
    
    if not class_names:
        print("[WARN] Could not load class names from metadata, using model's class names")
        class_names = list(model.names.values())
    
    print(f"\nRunning evaluation on {args.split} split...")
    print(f"  Image size: {args.imgsz}")
    print(f"  Batch size: {args.batch}")
    print(f"  Device: {args.device}")
    print(f"  Conf threshold: {args.conf_thres}")
    print(f"  IoU threshold: {args.iou_thres}\n")
    
    # Run validation
    results = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=args.conf_thres,
        iou=args.iou_thres,
        verbose=True,
    )
    
    # Extract metrics
    map50, map5095, small, medium, large = extract_metrics(model)
    per_class_map = fetch_per_class_map(model, class_names)
    
    # Calculate rare class metrics
    rare_scores = [per_class_map[c] for c in rare_classes if c in per_class_map]
    rare_mean = sum(rare_scores) / len(rare_scores) if rare_scores else None
    
    # Print summary
    print("\n" + "="*70)
    print(f"TEST SET EVALUATION RESULTS ({args.split.upper()} SPLIT)")
    print("="*70)
    print("\n📊 Overall Metrics:")
    print(format_metric("mAP50", map50))
    print(format_metric("mAP50-95", map5095))
    
    print("\n📏 Size-based Metrics:")
    print(format_metric("Small objects mAP50-95", small))
    print(format_metric("Medium objects mAP50-95", medium))
    print(format_metric("Large objects mAP50-95", large))
    
    print(f"\n🔍 Rare Class Performance (n={len(rare_classes)}):")
    print(format_metric("Mean Rare Class AP50", rare_mean))
    
    if per_class_map and rare_classes:
        print("\n  Top 5 Rare Classes:")
        rare_with_scores = [(c, per_class_map.get(c, 0.0)) for c in rare_classes]
        rare_with_scores.sort(key=lambda x: x[1], reverse=True)
        for i, (cls, score) in enumerate(rare_with_scores[:5], 1):
            print(f"    {i}. {cls}: {score*100:.2f}%")
        
        print("\n  Bottom 5 Rare Classes:")
        for i, (cls, score) in enumerate(rare_with_scores[-5:][::-1], 1):
            print(f"    {i}. {cls}: {score*100:.2f}%")
    
    print("\n📈 Per-Class AP50 (All Classes):")
    sorted_classes = sorted(per_class_map.items(), key=lambda x: x[1], reverse=True)
    for cls, score in sorted_classes[:10]:
        rare_marker = " [RARE]" if cls in rare_classes else ""
        print(f"  {cls}: {score*100:.2f}%{rare_marker}")
    if len(sorted_classes) > 10:
        print(f"  ... and {len(sorted_classes) - 10} more classes")
    
    # Save results to JSON
    output_data = {
        "model_path": str(args.model),
        "data_yaml": str(args.data),
        "split": args.split,
        "evaluation_config": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "conf_thres": args.conf_thres,
            "iou_thres": args.iou_thres,
        },
        "overall_metrics": {
            "map50": map50,
            "map50_95": map5095,
        },
        "size_based_metrics": {
            "small": small,
            "medium": medium,
            "large": large,
        },
        "rare_class_metrics": {
            "num_rare_classes": len(rare_classes),
            "mean_rare_ap50": rare_mean,
            "rare_classes": rare_classes,
        },
        "per_class_ap50": per_class_map,
    }
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Results saved to {args.output}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
