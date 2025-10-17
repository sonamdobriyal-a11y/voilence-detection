from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 classification model for violence detection.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/violence_cls"),
        help="Path to dataset root containing train/val/test split directories.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-cls.pt",
        help="Pretrained classification checkpoint to fine-tune.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=64,
        help="Batch size.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=224,
        help="Input image size (images are square).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Training device (cpu or cuda device string).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/classify"),
        help="Project directory for Ultralytics outputs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="violence_yolov8n_cls",
        help="Run name inside the project directory.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_dir = args.data
    if not (data_dir / "train").exists():
        raise FileNotFoundError(f"Could not find train split at {data_dir / 'train'}")

    model = YOLO(args.model)
    model.train(
        data=str(data_dir),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
