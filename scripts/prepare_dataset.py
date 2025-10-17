from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2


LABEL_MAP = {
    "Violence": "violence",
    "NonViolence": "non_violence",
}


def discover_videos(dataset_root: Path) -> Dict[str, List[Path]]:
    """Collect videos grouped by label directory."""
    videos: Dict[str, List[Path]] = {}
    for label_dir, label in LABEL_MAP.items():
        src_dir = dataset_root / label_dir
        if not src_dir.exists():
            raise FileNotFoundError(f"Expected directory {src_dir} for label '{label}'.")
        videos[label] = sorted(src_dir.glob("*.mp4"))
    return videos


def split_videos(
    videos: Dict[str, List[Path]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, Dict[str, List[Path]]]:
    """Split videos into train/val/test preserving label balance."""
    random.seed(seed)
    splits: Dict[str, Dict[str, List[Path]]] = {
        "train": {label: [] for label in videos},
        "val": {label: [] for label in videos},
        "test": {label: [] for label in videos},
    }
    for label, files in videos.items():
        files_copy = files[:]
        random.shuffle(files_copy)
        n = len(files_copy)
        n_train = math.floor(n * train_ratio)
        n_val = math.floor(n * val_ratio)
        train_files = files_copy[:n_train]
        val_files = files_copy[n_train : n_train + n_val]
        test_files = files_copy[n_train + n_val :]
        splits["train"][label] = train_files
        splits["val"][label] = val_files
        splits["test"][label] = test_files
    return splits


def ensure_dirs(output_root: Path) -> None:
    for split in ("train", "val", "test"):
        for label in LABEL_MAP.values():
            (output_root / split / label).mkdir(parents=True, exist_ok=True)


def extract_frames(
    video_path: Path,
    dest_dir: Path,
    frame_step: int,
    resize: Tuple[int, int] | None,
    max_frames: int | None,
) -> int:
    """Extract frames from a single video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video {video_path}")

    frame_idx = 0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                if resize:
                    frame = cv2.resize(frame, resize)
                frame_name = f"{video_path.stem}_f{frame_idx:06d}.jpg"
                out_path = dest_dir / frame_name
                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(f"Failed to write frame {out_path}")
                saved += 1
                if max_frames and saved >= max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()
    return saved


def build_dataset(
    dataset_root: Path,
    output_root: Path,
    frame_step: int,
    resize: Tuple[int, int] | None,
    max_frames: int | None,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> None:
    videos = discover_videos(dataset_root)
    splits = split_videos(videos, train_ratio, val_ratio, seed)
    ensure_dirs(output_root)

    for split, labels in splits.items():
        for label, video_files in labels.items():
            dest_dir = output_root / split / label
            print(f"[{split}] {label}: processing {len(video_files)} videos")
            total_frames = 0
            for video_path in video_files:
                saved = extract_frames(
                    video_path,
                    dest_dir,
                    frame_step=frame_step,
                    resize=resize,
                    max_frames=max_frames,
                )
                total_frames += saved
            print(f"[{split}] {label}: extracted {total_frames} frames")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare YOLO classification dataset from violence videos."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("Real Life Violence Dataset"),
        help="Root directory containing Violence/NonViolence subfolders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/violence_cls"),
        help="Output directory for extracted frames arranged by split/label.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=15,
        help="Extract one frame every N frames.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(224, 224),
        help="Resize frames to this width/height. Use --img-size -1 -1 to keep original size.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=200,
        help="Maximum frames to extract per video (set to 0 for unlimited).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Fraction of videos for training split.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of videos for validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val/test split.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.img_size[0] <= 0 or args.img_size[1] <= 0:
        resize = None
    else:
        resize = (args.img_size[0], args.img_size[1])

    max_frames = None if args.max_frames <= 0 else args.max_frames

    val_ratio = args.val_ratio
    train_ratio = args.train_ratio
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    build_dataset(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        frame_step=args.frame_step,
        resize=resize,
        max_frames=max_frames,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
