from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import logging
import optuna
import yaml
from optuna import Trial
from optuna.pruners import MedianPruner
from ultralytics import YOLO

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

# Default metric key fallbacks emitted by Ultralytics trainers
MAP50_KEYS = ["metrics/mAP50(B)", "metrics/mAP50"]
MAP5095_KEYS = ["metrics/mAP50-95(B)", "metrics/mAP50-95"]
SMALL_KEYS = ["metrics/mAP50(S)", "metrics/mAP50-95(S)"]
MEDIUM_KEYS = ["metrics/mAP50(M)", "metrics/mAP50-95(M)"]
LARGE_KEYS = ["metrics/mAP50(L)", "metrics/mAP50-95(L)"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna-powered hyperparameter search for Ultralytics YOLO.")
    parser.add_argument("--data", type=Path, default=Path("datasets/litter/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--base-model", type=str, default="yolov8m.pt", help="YOLO model to fine-tune (checkpoint or config)")
    parser.add_argument("--project", type=Path, default=Path("runs/optuna"), help="Ultralytics project folder for runs")
    parser.add_argument("--study-name", type=str, default="yolo_litter_optuna", help="Optuna study name")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URI (e.g. sqlite:///optuna.db)")
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials")
    parser.add_argument("--timeout", type=int, default=None, help="Timeout in seconds for the whole study")
    parser.add_argument("--epochs", type=int, default=60, help="Epochs per trial (keep small for search)")
    parser.add_argument("--imgsz", type=int, default=896, help="Image size passed to YOLO")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience per trial")
    parser.add_argument("--device", type=str, default="0", help="YOLO device argument (e.g. '0', '0,1', 'cpu')")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--optimizer", type=str, default="auto", help="YOLO optimizer (auto, SGD, Adam, AdamW...)")
    parser.add_argument("--cache", type=str, default="ram", help="YOLO cache option (ram, disk, False)")
    parser.add_argument("--map50-weight", type=float, default=0.7, help="Weight for mAP50 when computing Optuna objective")
    parser.add_argument("--map5095-weight", type=float, default=0.3, help="Weight for mAP50-95 when computing Optuna objective")
    parser.add_argument("--expect-map50", type=float, nargs=2, default=(0.55, 0.70), help="Expected mAP50 (min max)")
    parser.add_argument("--expect-map5095", type=float, nargs=2, default=(0.30, 0.45), help="Expected mAP50-95 (min max)")
    parser.add_argument("--expect-rare-ap", type=float, nargs=2, default=(0.10, 0.30), help="Expected AP for rare classes")
    parser.add_argument("--rare-class-meta", type=Path, default=Path("datasets/litter/clean_metadata.json"), help="Metadata JSON that lists rare classes")
    parser.add_argument("--hyp-output", type=Path, default=Path("configs/hyp_optuna_best.yaml"), help="Where to store the best sampled hyperparameters")
    parser.add_argument("--summary-json", type=Path, default=Path("configs/optuna_best_summary.json"), help="Where to dump best-trial metrics")
    return parser.parse_args()


def load_class_names(data_path: Path) -> List[str]:
    with data_path.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    names = data_cfg.get("names")
    if isinstance(names, dict):
        ordered = [name for _, name in sorted(names.items(), key=lambda kv: int(kv[0]))]  # type: ignore[arg-type]
        return ordered
    if isinstance(names, list):
        return names
    raise ValueError("Could not read class names from data.yaml")


def load_rare_classes(meta_path: Path) -> List[str]:
    if not meta_path.exists():
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    rare = payload.get("rare_classes", {})
    return list(rare.keys()) if isinstance(rare, dict) else []


def suggest_params(trial: Trial) -> Dict[str, float]:
    """Sample hyperparameters compatible with Ultralytics YOLOv8/v11."""
    params = {
        # Learning rate & optimizer
        "lr0": trial.suggest_float("lr0", 5e-5, 5e-3, log=True),
        "lrf": trial.suggest_float("lrf", 0.01, 0.2),
        "momentum": trial.suggest_float("momentum", 0.85, 0.975),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        "warmup_epochs": trial.suggest_float("warmup_epochs", 1.0, 5.0),
        "warmup_momentum": trial.suggest_float("warmup_momentum", 0.6, 0.95),
        
        # Loss weights (box, cls, dfl are valid for YOLOv8+)
        "box": trial.suggest_float("box", 4.0, 10.0),
        "cls": trial.suggest_float("cls", 0.5, 3.0),
        "dfl": trial.suggest_float("dfl", 0.5, 2.0),
        
        # Color augmentation
        "hsv_h": trial.suggest_float("hsv_h", 0.005, 0.05),
        "hsv_s": trial.suggest_float("hsv_s", 0.1, 0.9),
        "hsv_v": trial.suggest_float("hsv_v", 0.1, 0.9),
        
        # Geometric augmentation
        "degrees": trial.suggest_float("degrees", 0.0, 15.0),
        "translate": trial.suggest_float("translate", 0.0, 0.2),
        "scale": trial.suggest_float("scale", 0.2, 0.8),
        "shear": trial.suggest_float("shear", 0.0, 0.3),
        "perspective": trial.suggest_float("perspective", 0.0, 0.001),
        "flipud": trial.suggest_float("flipud", 0.0, 0.2),
        "fliplr": trial.suggest_float("fliplr", 0.2, 0.8),
        
        # Mix augmentation
        "mosaic": trial.suggest_float("mosaic", 0.5, 1.0),
        "mixup": trial.suggest_float("mixup", 0.0, 0.3),
        "copy_paste": trial.suggest_float("copy_paste", 0.0, 0.3),
        
        # Other augmentation
        "erasing": trial.suggest_float("erasing", 0.0, 0.4),
        
        # Note: Removed deprecated/invalid params:
        # - 'obj': not valid in YOLOv8+ (use 'kobj' if needed, but typically not tuned)
        # - 'fl_gamma': focal loss not directly exposed as hyperparameter
        # - 'blur': not a standard YOLO augmentation parameter
        # - 'anchor_t': anchors are auto-computed in anchor-free YOLO
    }
    return params


def pick_metric(metrics: Dict[str, float], candidates: Sequence[str]) -> Optional[float]:
    for key in candidates:
        value = metrics.get(key)
        if value is not None:
            return float(value)
    return None


def read_results_file(run_dir: Path) -> Dict[str, float]:
    json_path = run_dir / "results.json"
    if not json_path.exists():
        return {}
    try:
        with json_path.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        if isinstance(rows, list) and rows:
            return rows[-1]
    except json.JSONDecodeError:
        return {}
    return {}


def extract_metrics(model: YOLO) -> Tuple[float, float, Optional[float], Optional[float], Optional[float]]:
    trainer = getattr(model, "trainer", None)
    metrics_dict: Dict[str, float] = {}
    if trainer and getattr(trainer, "metrics", None):
        metrics_dict.update(trainer.metrics)
    save_dir = Path(getattr(trainer, "save_dir", Path("."))) if trainer else Path(".")
    if not metrics_dict:
        metrics_dict = read_results_file(save_dir)
    map50 = pick_metric(metrics_dict, MAP50_KEYS) or 0.0
    map5095 = pick_metric(metrics_dict, MAP5095_KEYS) or 0.0
    small = pick_metric(metrics_dict, SMALL_KEYS)
    medium = pick_metric(metrics_dict, MEDIUM_KEYS)
    large = pick_metric(metrics_dict, LARGE_KEYS)
    return map50, map5095, small, medium, large


def fetch_per_class_map(model: YOLO, class_names: Sequence[str]) -> Dict[str, float]:
    """Fetch per-class AP50 from validator results."""
    logging.info("Fetching per-class mAP50 metrics.")
    trainer = getattr(model, "trainer", None)
    validator = getattr(trainer, "validator", None) if trainer else None
    metrics = getattr(validator, "metrics", None) if validator else None

    per_class: Dict[str, float] = {}
    if not metrics:
        logging.warning("Metrics not found in validator. Returning empty per-class metrics.")
        return per_class

    # Try to get class_result - it might be a method or attribute depending on version
    class_result = None
    if hasattr(metrics, "class_result"):
        class_result_attr = getattr(metrics, "class_result")
        # Check if it's a method (callable) or direct attribute
        if callable(class_result_attr):
            try:
                class_result = class_result_attr()
            except Exception as e:
                logging.error(f"Error calling class_result method: {e}")
        else:
            class_result = class_result_attr

    if class_result is None or not hasattr(class_result, "__iter__"):
        logging.warning("class_result is not iterable or None. Returning empty per-class metrics.")
        return per_class

    for row in class_result:
        try:
            class_idx = int(row[0])
            ap50 = float(row[3]) if len(row) > 3 else float(row[2])
            if class_idx < len(class_names):
                name = class_names[class_idx]
                per_class[name] = ap50
        except (ValueError, IndexError, TypeError) as e:
            logging.error(f"Error processing class_result row {row}: {e}")
            continue

    logging.info("Successfully fetched per-class mAP50 metrics.")
    return per_class


def evaluate_expectations(name: str, value: Optional[float], target: Tuple[float, float]) -> str:
    if value is None:
        return f"{name}: N/A (not reported)"
    low, high = target
    status = "✅" if low <= value <= high else ("⚠️" if value < low else "⚠️ high")
    return f"{name}: {value*100:.2f}% (target {low*100:.0f}-{high*100:.0f}%) {status}"


def cleanup_cuda() -> None:
    if torch is not None and torch.cuda.is_available():  # pragma: no cover
        torch.cuda.empty_cache()


def objective_builder(args: argparse.Namespace, class_names: List[str], rare_classes: List[str]):
    def objective(trial: Trial) -> float:
        params = suggest_params(trial)
        run_name = f"{args.study_name}_trial{trial.number:03d}"
        overrides = {
            "data": str(args.data),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
            "workers": args.workers,
            "patience": args.patience,
            "project": str(args.project),
            "name": run_name,
            "exist_ok": True,
            "seed": args.seed,
            "optimizer": args.optimizer,
            "cache": args.cache,
            "verbose": False,
        }
        overrides.update(params)

        model = YOLO(args.base_model)
        try:
            model.train(**overrides)
        except Exception as exc:
            cleanup_cuda()
            raise optuna.TrialPruned(f"Training failed: {exc}")

        map50, map5095, small, medium, large = extract_metrics(model)
        per_class_map = fetch_per_class_map(model, class_names)

        rare_scores = [per_class_map[c] for c in rare_classes if c in per_class_map]
        rare_mean = sum(rare_scores) / len(rare_scores) if rare_scores else None

        score = args.map50_weight * map50 + args.map5095_weight * map5095
        trial.set_user_attr("run_name", run_name)
        trial.set_user_attr("map50", map50)
        trial.set_user_attr("map5095", map5095)
        trial.set_user_attr("rare_ap50", rare_mean)
        trial.set_user_attr("small", small)
        trial.set_user_attr("medium", medium)
        trial.set_user_attr("large", large)

        print("\nMetric summary for", run_name)
        print("-", evaluate_expectations("mAP50", map50, tuple(args.expect_map50)))
        print("-", evaluate_expectations("mAP50-95", map5095, tuple(args.expect_map5095)))
        print("-", evaluate_expectations("Rare AP", rare_mean, tuple(args.expect_rare_ap)))
        if small is not None:
            print("- Small objects mAP50-95: {:.2f}%".format(small * 100))
        if medium is not None:
            print("- Medium objects mAP50-95: {:.2f}%".format(medium * 100))
        if large is not None:
            print("- Large objects mAP50-95: {:.2f}%".format(large * 100))

        cleanup_cuda()
        trial.report(score, step=args.epochs)
        return score

    return objective


def save_best_outputs(args: argparse.Namespace, study: optuna.Study) -> None:
    best = study.best_trial
    best_params = best.params
    payload = {
        "base_model": args.base_model,
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "optimizer": args.optimizer,
        "device": args.device,
        "hyperparameters": best_params,
    }
    args.hyp_output.parent.mkdir(parents=True, exist_ok=True)
    with args.hyp_output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    summary = {
        "objective": best.value,
        "map50": best.user_attrs.get("map50"),
        "map50_95": best.user_attrs.get("map5095"),
        "rare_ap50": best.user_attrs.get("rare_ap50"),
        "small": best.user_attrs.get("small"),
        "medium": best.user_attrs.get("medium"),
        "large": best.user_attrs.get("large"),
        "trial": best.number,
        "run_name": best.user_attrs.get("run_name"),
        "hyperparameters": best_params,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nBest trial metrics:")
    for key, value in summary.items():
        if key == "hyperparameters":
            continue
        print(f"  {key}: {value}")
    print(f"\nSaved best hyperparameters to {args.hyp_output}")


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.data)
    rare_classes = load_rare_classes(args.rare_class_meta)

    objective = objective_builder(args, class_names, rare_classes)
    pruner = MedianPruner(n_startup_trials=max(2, min(5, args.trials // 2)))
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="maximize",
        load_if_exists=True,
        pruner=pruner,
    )

    study.optimize(objective, n_trials=args.trials, timeout=args.timeout)
    
    # Check if any trials completed successfully
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        print("\n❌ ERROR: No trials completed successfully!")
        print(f"Total trials: {len(study.trials)}")
        print(f"Pruned/Failed: {len([t for t in study.trials if t.state != optuna.trial.TrialState.COMPLETE])}")
        print("\nCheck the errors above and ensure:")
        print("  1. Ultralytics is installed correctly")
        print("  2. data.yaml path is correct")
        print("  3. GPU is available (if using device=0)")
        print("  4. All hyperparameters are valid for your Ultralytics version")
        sys.exit(1)
    
    print(f"\n✅ {len(completed_trials)} trials completed successfully!")
    save_best_outputs(args, study)


if __name__ == "__main__":
    main()
