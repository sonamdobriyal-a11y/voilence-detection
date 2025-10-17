from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

try:
    import cloudinary
except ImportError:  # pragma: no cover - optional dependency
    cloudinary = None  # type: ignore[assignment]

try:
    import firebase_admin
    from firebase_admin import credentials, firestore
except ImportError:  # pragma: no cover - optional dependency
    firebase_admin = None  # type: ignore[assignment]
    credentials = None  # type: ignore[assignment]
    firestore = None  # type: ignore[assignment]


@dataclass
class IntegrationStatus:
    configured: bool
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        payload = {"configured": self.configured}
        payload.update(self.details)
        return payload


def _configure_cloudinary() -> IntegrationStatus:
    if cloudinary is None:
        return IntegrationStatus(False, {"message": "cloudinary package not installed"})

    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
    api_key = os.getenv("CLOUDINARY_API_KEY")
    api_secret = os.getenv("CLOUDINARY_API_SECRET")

    if not (cloud_name and api_key and api_secret):
        return IntegrationStatus(
            False,
            {
                "cloud_name": cloud_name or "",
                "message": "Missing CLOUDINARY_* environment variables.",
            },
        )

    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret,
        secure=True,
    )

    return IntegrationStatus(
        True,
        {
            "cloud_name": cloud_name,
        },
    )


def _load_firebase_credentials() -> Optional[Any]:
    if firebase_admin is None or credentials is None:
        return None

    creds_path = os.getenv("FIREBASE_CREDENTIALS")
    creds_json = os.getenv("FIREBASE_CREDENTIALS_JSON")

    if creds_path:
        try:
            return credentials.Certificate(creds_path)
        except Exception:
            return None

    if creds_json:
        try:
            parsed = json.loads(creds_json)
        except json.JSONDecodeError:
            return None
        try:
            return credentials.Certificate(parsed)
        except Exception:
            return None

    return None


def _configure_firebase() -> IntegrationStatus:
    if firebase_admin is None or credentials is None or firestore is None:
        return IntegrationStatus(False, {"message": "firebase-admin package not installed"})

    if firebase_admin._apps:
        app = next(iter(firebase_admin._apps.values()))
        project_id = getattr(app, "project_id", None)
        return IntegrationStatus(True, {"project_id": project_id})

    creds = _load_firebase_credentials()
    if creds is None:
        return IntegrationStatus(
            False,
            {
                "message": "Provide FIREBASE_CREDENTIALS (path) or FIREBASE_CREDENTIALS_JSON.",
            },
        )

    try:
        app = firebase_admin.initialize_app(creds)
    except Exception as exc:  # pragma: no cover - configuration errors
        return IntegrationStatus(False, {"message": str(exc)})

    project_id = getattr(app, "project_id", None)

    # Warm up Firestore to validate credentials
    try:
        client = firestore.client(app=app)
        client.collections()  # noqa: B018 - trigger lazy init
    except Exception as exc:
        return IntegrationStatus(False, {"message": str(exc)})

    return IntegrationStatus(
        True,
        {
            "project_id": project_id,
        },
    )


def gather_integration_status() -> Dict[str, Dict[str, Any]]:
    """Return integration readiness for Cloudinary and Firebase."""
    statuses = {
        "cloudinary": _configure_cloudinary().to_dict(),
        "firebase": _configure_firebase().to_dict(),
    }
    return statuses


def store_contact(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a simple contact record in Firebase when configured."""
    if firebase_admin is None or firestore is None:
        raise RuntimeError("firebase-admin is not installed.")

    if not firebase_admin._apps:
        status = _configure_firebase()
        if not status.configured:
            raise RuntimeError(status.details.get("message", "Firebase is not configured."))

    app = next(iter(firebase_admin._apps.values()))
    client = firestore.client(app=app)
    doc_ref = client.collection("vdp_contacts").document()
    doc_ref.set(payload)
    return {"id": doc_ref.id}
