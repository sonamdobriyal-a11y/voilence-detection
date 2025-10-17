from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from flask import Flask, Response, abort, jsonify, render_template, request, send_file, url_for

from dashboard.integrations import gather_integration_status, store_contact

DEFAULT_DB = Path("violence_events.db")
DEFAULT_CLIPS_ROOT = Path(".")
VIDEO_MIMETYPE = "video/mp4"


def create_app(database: Path, clips_root: Path) -> Flask:
    app = Flask(__name__)
    app.config["DATABASE_PATH"] = database.resolve()
    app.config["CLIPS_ROOT"] = clips_root.resolve()
    return app


def get_connection(app: Flask) -> sqlite3.Connection:
    conn = sqlite3.connect(app.config["DATABASE_PATH"])
    conn.row_factory = sqlite3.Row
    return conn


def resolve_clip_path(raw_path: str, clips_root: Path) -> Optional[Path]:
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = clips_root / candidate
    try:
        resolved = candidate.resolve(strict=False)
    except Exception:
        resolved = candidate
    return resolved


def deserialize_event_time(value: str) -> tuple[str, str]:
    try:
        dt = datetime.fromisoformat(value)
        return value, dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return value, value


def format_filesize(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def register_routes(app: Flask) -> None:
    def _collect_clips_and_stats() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        conn = get_connection(app)
        rows = conn.execute(
            """
            SELECT *
            FROM clips
            ORDER BY datetime(event_time) DESC
            """
        ).fetchall()
        conn.close()

        clips: list[dict[str, Any]] = []
        highest_confidence: Optional[float] = None
        total_duration = 0.0
        latest_event: Optional[dict[str, str]] = None

        for idx, row in enumerate(rows):
            iso_time, friendly_time = deserialize_event_time(row["event_time"])
            if idx == 0:
                latest_event = {"iso": iso_time, "friendly": friendly_time}

            resolved_path = resolve_clip_path(row["file_path"], app.config["CLIPS_ROOT"])
            file_exists = resolved_path.exists() if resolved_path else False
            file_size = format_filesize(resolved_path.stat().st_size) if file_exists else "N/A"

            confidence = row["confidence"]
            if confidence is not None:
                highest_confidence = confidence if highest_confidence is None else max(highest_confidence, confidence)

            duration = row["duration"] or 0.0
            total_duration += duration

            clips.append(
                {
                    "id": row["id"],
                    "event_time": iso_time,
                    "event_time_display": friendly_time,
                    "confidence": confidence,
                    "duration": row["duration"],
                    "duration_display": f"{duration:.1f} s" if row["duration"] is not None else "N/A",
                    "frame_rate": row["frame_rate"],
                    "file_path": row["file_path"],
                    "file_exists": file_exists,
                    "file_size": file_size,
                    "video_url": url_for("clip_video", clip_id=row["id"]),
                    "download_url": url_for("download_clip", clip_id=row["id"]),
                }
            )

        stats = {
            "total_clips": len(clips),
            "latest_event": latest_event,
            "highest_confidence": highest_confidence,
            "total_duration": total_duration,
        }

        return clips, stats

    @app.route("/")
    def home() -> str:
        clips, stats = _collect_clips_and_stats()
        integrations = gather_integration_status()
        return render_template(
            "home.html",
            stats=stats,
            featured_clips=clips[:3],
            integrations=integrations,
        )

    @app.route("/dashboard")
    def dashboard_view() -> str:
        clips, stats = _collect_clips_and_stats()
        return render_template("index.html", clips=clips, stats=stats)

    @app.route("/clips/<int:clip_id>/video")
    def clip_video(clip_id: int):
        return _serve_clip(app, clip_id, download=False)

    @app.route("/clips/<int:clip_id>/download")
    def download_clip(clip_id: int):
        return _serve_clip(app, clip_id, download=True)

    @app.post("/contacts")
    def submit_contact():
        data = request.get_json(silent=True) or {}
        name = (data.get("name") or "").strip()
        email = (data.get("email") or "").strip()
        message = (data.get("message") or "").strip()

        if not (name and email and message):
            return jsonify({"ok": False, "message": "Name, email, and message are required."}), 400

        payload = {
            "name": name,
            "email": email,
            "message": message,
            "submitted_at": datetime.utcnow().isoformat(),
        }

        try:
            result = store_contact(payload)
        except Exception as exc:  # pragma: no cover - integration errors
            return jsonify({"ok": False, "message": str(exc)}), 400

        return jsonify({"ok": True, "id": result["id"]})


def _serve_clip(app: Flask, clip_id: int, download: bool) -> Response:
    conn = get_connection(app)
    row = conn.execute(
        """
        SELECT id, file_path, video
        FROM clips
        WHERE id = ?
        """,
        (clip_id,),
    ).fetchone()
    conn.close()

    if row is None:
        abort(404)

    resolved_path = resolve_clip_path(row["file_path"], app.config["CLIPS_ROOT"])
    if resolved_path and resolved_path.exists():
        return send_file(
            resolved_path,
            mimetype=VIDEO_MIMETYPE,
            as_attachment=download,
            download_name=resolved_path.name if download else None,
        )

    blob = row["video"]
    if not blob:
        abort(404)

    response = Response(blob, mimetype=VIDEO_MIMETYPE)
    if download:
        response.headers["Content-Disposition"] = f'attachment; filename="clip_{clip_id}.mp4"'
    return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dashboard for reviewing violence detection clips.")
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB,
        help="Path to the SQLite database generated by live_detect.py.",
    )
    parser.add_argument(
        "--clips-root",
        type=Path,
        default=DEFAULT_CLIPS_ROOT,
        help="Base directory used to resolve relative file paths stored in the database.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host/IP to bind the dashboard server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the dashboard server.")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.database, args.clips_root)
    register_routes(app)
    print(f"Dashboard ready at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
