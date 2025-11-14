# Computer Vision Project: YOLO Model Training and Optimization

## Overview
This project focuses on training and optimizing YOLO (You Only Look Once) models for object detection tasks. It includes dataset preparation, hyperparameter tuning using Optuna, and evaluation of the trained models.

## Table of Contents
1. [Introduction to YOLO](#introduction-to-yolo)
2. [Project Structure](#project-structure)
3. [Setup Instructions](#setup-instructions)
4. [Workflow](#workflow)
5. [Scripts and Their Usage](#scripts-and-their-usage)
6. [Hyperparameter Tuning with Optuna](#hyperparameter-tuning-with-optuna)
7. [Evaluation and Metrics](#evaluation-and-metrics)
8. [Logging and Debugging](#logging-and-debugging)

---

## Introduction to YOLO
YOLO (You Only Look Once) is a state-of-the-art, real-time object detection system. It divides images into a grid and predicts bounding boxes and class probabilities for each grid cell. YOLO is widely used for its speed and accuracy.

### Key Features:
- Real-time object detection.
- Unified architecture for end-to-end training.
- Supports multiple versions (YOLOv3, YOLOv4, YOLOv5, YOLOv8).

---

## Project Structure
```
meta_df.csv
README.md
requirements.txt
yolo11n.pt
yolov8m.pt
configs/
    hyp_litter.yaml
    hyp_optuna_best.yaml
    optuna_best_summary.json
CV/
    ... (Python virtual environment files)
data/
    ... (Raw image data)
datasets/
    litter/
        data.yaml
        train_files.txt
        val_files.txt
        test_files.txt
        images/
        labels/
runs/
    optuna/
        ... (Optuna trial results)
scripts/
    copy_paste_augment.py
    evaluate_test.py
    optuna_tuner.py
    prepare_dataset.py
```

---

## Setup Instructions

### Prerequisites
- Python 3.10 or higher
- CUDA-compatible GPU (for training with YOLO)
- Required Python packages (see `requirements.txt`)

### Installation
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Computervision
   ```
2. Set up the Python virtual environment:
   ```bashh
   python -m venv CV
   .\CV\Scripts\activate
   pip install -r requirements.txt
   ```
3. Verify the installation:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

---

## Workflow

### 1. Dataset Preparation
Use the `prepare_dataset.py` script to clean and split the dataset into training, validation, and test sets.
```bash
python .\scripts\prepare_dataset.py \
  --csv meta_df.csv \
  --images-root data \
  --output-root datasets/litter \
  --train-ratio 0.7 \
  --val-ratio 0.15 \
  --test-ratio 0.15
```

### 2. Data Augmentation
Use the `copy_paste_augment.py` script to generate synthetic images for rare classes.
```bash
python .\scripts\copy_paste_augment.py \
  --dataset-root datasets/litter \
  --split train \
  --per-class 15
```

### 3. Hyperparameter Tuning
Run the `optuna_tuner.py` script to find the best hyperparameters for YOLO.
```bash
python .\scripts\optuna_tuner.py \
  --data datasets/litter/data.yaml \
  --base-model yolov8m.pt \
  --project runs/optuna \
  --study-name litter_opt_v2 \
  --trials 3 \
  --epochs 30 \
  --imgsz 640 \
  --batch 8 \
  --device 0
```

### 4. Model Evaluation
Evaluate the best model on the test set using `evaluate_test.py`.
```bash
python .\scripts\evaluate_test.py \
  --model runs/optuna/litter_opt_v2_trial002/weights/best.pt \
  --data datasets/litter/data.yaml \
  --split test
```

---

## Scripts and Their Usage

### 1. `prepare_dataset.py`
- **Purpose**: Prepares the dataset for YOLO training.
- **Key Arguments**:
  - `--csv`: Path to the metadata CSV file.
  - `--images-root`: Root directory of raw images.
  - `--output-root`: Output directory for YOLO-ready dataset.

### 2. `copy_paste_augment.py`
- **Purpose**: Generates synthetic images for rare classes.
- **Key Arguments**:
  - `--dataset-root`: Root directory of the YOLO dataset.
  - `--per-class`: Number of synthetic images per rare class.

### 3. `optuna_tuner.py`
- **Purpose**: Tunes YOLO hyperparameters using Optuna.
- **Key Arguments**:
  - `--data`: Path to `data.yaml`.
  - `--base-model`: YOLO model checkpoint.
  - `--trials`: Number of Optuna trials.

### 4. `evaluate_test.py`
- **Purpose**: Evaluates the trained YOLO model on the test set.
- **Key Arguments**:
  - `--model`: Path to the trained model.
  - `--data`: Path to `data.yaml`.

---

## Hyperparameter Tuning with Optuna
Optuna is used to optimize YOLO hyperparameters. The `optuna_tuner.py` script performs the following:
1. Samples hyperparameters.
2. Trains the YOLO model.
3. Evaluates the model and records metrics.
4. Saves the best hyperparameters to `configs/hyp_optuna_best.yaml`.

---

## Evaluation and Metrics
The `evaluate_test.py` script computes the following metrics:
- **mAP50**: Mean Average Precision at IoU threshold 0.5.
- **mAP50-95**: Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95.
- **Per-Class AP**: Average Precision for each class.

---

## Logging and Debugging
- All scripts use Python's `logging` module for detailed logs.
- Logs include:
  - Training progress.
  - Validation metrics.
  - Errors and warnings.

---

## References
- [YOLO Documentation](https://github.com/ultralytics/yolov5)
- [Optuna Documentation](https://optuna.org/)
