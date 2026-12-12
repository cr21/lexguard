"""Thin wrapper around Google Cloud Storage for raw documents."""

from functools import lru_cache

from google.cloud import storage
from google.oauth2 import service_account

from lexguard.config import get_settings


@lru_cache(maxsize=1)
def get_bucket() -> storage.Bucket:
    cfg = get_settings().gcs
    credentials = (
        service_account.Credentials.from_service_account_file(  # type: ignore[no-untyped-call]
            str(cfg.credentials_path)
        )
        if cfg.credentials_path
        else None  # Application Default Credentials
    )
    client = storage.Client(project=cfg.project_id, credentials=credentials)
    return client.bucket(cfg.bucket)


def upload_bytes(key: str, data: bytes, content_type: str = "application/pdf") -> str:
    get_bucket().blob(key).upload_from_string(data, content_type=content_type)
    return f"gs://{get_bucket().name}/{key}"


def download_bytes(key: str) -> bytes:
    return bytes(get_bucket().blob(key).download_as_bytes())


def exists(key: str) -> bool:
    return bool(get_bucket().blob(key).exists())
