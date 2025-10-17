from __future__ import annotations

import argparse
import sqlite3
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live violence detection with YOLO classification.")
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to trained YOLO classification weights (.pt).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source for OpenCV VideoCapture. Use integer camera index or video file path.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Confidence threshold to consider a frame violent.",
    )
    parser.add_argument(
        "--trigger-frames",
        type=int,
        default=5,
        help="Number of consecutive violent frames required to start recording.",
    )
    parser.add_argument(
        "--clip-duration",
        type=float,
        default=5.0,
        help="Clip duration (seconds) after a trigger. Resets while violence persists.",
    )
    parser.add_argument(
        "--buffer-seconds",
        type=float,
        default=2.0,
        help="Seconds of pre-event video to prepend to the saved clip.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/clips"),
        help="Directory where video clips are stored before they are inserted into the database.",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("violence_events.db"),
        help="SQLite database file to store captured clips.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show live video with overlayed confidence values.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for inference (cpu or cuda:X).",
    )
    parser.add_argument(
        "--min-clip-frames",
        type=int,
        default=15,
        help="Minimum number of frames required before writing a clip.",
    )
    return parser.parse_args()


def open_source(source: str) -> cv2.VideoCapture:
    if len(source) == 1 and source.isdigit():
        capture = cv2.VideoCapture(int(source))
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")
    return capture


def ensure_database(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time TEXT NOT NULL,
            confidence REAL NOT NULL,
            file_path TEXT NOT NULL,
            frame_rate REAL NOT NULL,
            duration REAL NOT NULL,
            video BLOB NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def prepare_writer(
    output_dir: Path,
    fps: float,
    frame_size: Tuple[int, int],
) -> Tuple[cv2.VideoWriter, Path, datetime]:
    output_dir.mkdir(parents=True, exist_ok=True)
    event_time = datetime.utcnow()
    filename = f"violence_{event_time.strftime('%Y%m%d_%H%M%S_%f')}.mp4"
    file_path = output_dir / filename
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(file_path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError("Failed to create video writer. Try changing codec or file extension.")
    return writer, file_path, event_time


def insert_clip(
    conn: sqlite3.Connection,
    file_path: Path,
    event_time: datetime,
    confidence: float,
    fps: float,
    frame_count: int,
) -> None:
    duration = 0.0 if fps <= 0 else frame_count / fps
    with file_path.open("rb") as f:
        blob = f.read()
    conn.execute(
        """
        INSERT INTO clips (
            event_time,
            confidence,
            file_path,
            frame_rate,
            duration,
            video
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            event_time.isoformat(timespec="seconds"),
            confidence,
            str(file_path),
            fps,
            duration,
            sqlite3.Binary(blob),
        ),
    )
    conn.commit()


def main() -> None:
    args = parse_args()

    model = YOLO(str(args.model))
    model.to(args.device)

    names = model.names
    if isinstance(names, dict):
        inverse = {v: k for k, v in names.items()}
        violence_idx = inverse.get("violence")
    else:
        try:
            violence_idx = list(names).index("violence")
        except ValueError:
            violence_idx = None

    if violence_idx is None:
        raise ValueError(f"Could not find 'violence' class in model names. Found: {names}")

    capture = open_source(args.source)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_size = (width, height)

    buffer_size = int(args.buffer_seconds * fps)
    frame_buffer: Deque[np.ndarray] = deque(maxlen=buffer_size)

    conn = ensure_database(args.database)

    violent_streak = 0
    recording = False
    writer: Optional[cv2.VideoWriter] = None
    clip_path: Optional[Path] = None
    clip_start_time: Optional[datetime] = None
    peak_confidence = 0.0
    remaining_frames = 0
    recorded_frames = 0
    clip_duration_frames = max(int(args.clip_duration * fps), args.min_clip_frames)

    try:
        while True:
            ret, frame = capture.read()
            if not ret:
                print("End of stream or camera disconnected.")
                break

            frame_copy = frame.copy()
            frame_buffer.append(frame_copy)

            results = model.predict(frame, verbose=False, stream=False)
            probs = results[0].probs.data if hasattr(results[0], "probs") else None
            if probs is None:
                print("Prediction did not return probabilities; stopping.")
                break
            conf = float(probs[violence_idx])

            if conf >= args.threshold:
                violent_streak += 1
            else:
                violent_streak = 0

            if recording:
                if writer is None:
                    raise RuntimeError("Recording flag set but writer is None.")
                writer.write(frame_copy)
                recorded_frames += 1
                remaining_frames -= 1
                peak_confidence = max(peak_confidence, conf)
                if conf >= args.threshold:
                    remaining_frames = clip_duration_frames
                if remaining_frames <= 0:
                    writer.release()
                    insert_clip(
                        conn,
                        clip_path,
                        clip_start_time,
                        peak_confidence,
                        fps,
                        recorded_frames,
                    )
                    print(f"Saved violence clip: {clip_path} (confidence={peak_confidence:.2f})")
                    recording = False
                    writer = None
                    clip_path = None
                    clip_start_time = None
                    peak_confidence = 0.0
                    recorded_frames = 0
            elif violent_streak >= args.trigger_frames:
                writer, clip_path, clip_start_time = prepare_writer(args.output_dir, fps, frame_size)
                peak_confidence = conf
                remaining_frames = clip_duration_frames
                recorded_frames = 0
                # Prepend buffered frames.
                for buffered_frame in frame_buffer:
                    writer.write(buffered_frame)
                    recorded_frames += 1

                writer.write(frame_copy)
                recorded_frames += 1

                frame_buffer.clear()
                violent_streak = 0
                recording = True
                print(f"Started recording violence clip: {clip_path}")

            if args.display:
                text = f"Violence: {conf:.2f}"
                color = (0, 0, 255) if conf >= args.threshold else (0, 255, 0)
                cv2.putText(
                    frame,
                    text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Violence Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Exit requested by user.")
                    break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
            if clip_path and clip_start_time and recorded_frames >= args.min_clip_frames:
                insert_clip(
                    conn,
                    clip_path,
                    clip_start_time,
                    peak_confidence,
                    fps,
                    recorded_frames,
                )
                print(f"Saved partial clip on exit: {clip_path}")
            elif clip_path and clip_path.exists():
                clip_path.unlink(missing_ok=True)
        cv2.destroyAllWindows()
        conn.close()


if __name__ == "__main__":
    main()
