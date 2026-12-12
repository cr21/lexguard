from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import pytest

from lexguard import storage


def make_settings(credentials_path: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        gcs=SimpleNamespace(
            bucket="test-bucket",
            project_id="test-project",
            credentials_path=credentials_path,
        )
    )


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """Replace the GCS client so no test touches the network or needs credentials."""
    client_cls = MagicMock(name="storage.Client")
    client_cls.return_value.bucket.return_value.name = "test-bucket"
    monkeypatch.setattr("lexguard.storage.storage.Client", client_cls)
    monkeypatch.setattr(storage, "get_settings", make_settings)
    storage.get_bucket.cache_clear()
    yield client_cls
    storage.get_bucket.cache_clear()


@pytest.fixture
def blob(fake_client: MagicMock) -> MagicMock:
    return cast(MagicMock, fake_client.return_value.bucket.return_value.blob.return_value)


def test_get_bucket_uses_default_credentials_when_no_key_file(fake_client: MagicMock) -> None:
    bucket = storage.get_bucket()

    fake_client.assert_called_once_with(project="test-project", credentials=None)
    fake_client.return_value.bucket.assert_called_once_with("test-bucket")
    assert bucket is fake_client.return_value.bucket.return_value


def test_get_bucket_uses_service_account_key_file(
    fake_client: MagicMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_file = tmp_path / "sa-key.json"
    from_file = MagicMock(name="from_service_account_file")
    monkeypatch.setattr(
        "lexguard.storage.service_account.Credentials.from_service_account_file", from_file
    )
    monkeypatch.setattr(storage, "get_settings", lambda: make_settings(key_file))

    storage.get_bucket()

    from_file.assert_called_once_with(str(key_file))
    fake_client.assert_called_once_with(project="test-project", credentials=from_file.return_value)


def test_get_bucket_is_cached(fake_client: MagicMock) -> None:
    assert storage.get_bucket() is storage.get_bucket()
    fake_client.assert_called_once()


def test_upload_bytes_writes_blob_and_returns_gs_uri(
    fake_client: MagicMock, blob: MagicMock
) -> None:
    uri = storage.upload_bytes("raw/contract.pdf", b"%PDF-1.7")

    fake_client.return_value.bucket.return_value.blob.assert_called_with("raw/contract.pdf")
    blob.upload_from_string.assert_called_once_with(b"%PDF-1.7", content_type="application/pdf")
    assert uri == "gs://test-bucket/raw/contract.pdf"


def test_upload_bytes_passes_custom_content_type(blob: MagicMock) -> None:
    storage.upload_bytes("raw/filing.html", b"<html/>", content_type="text/html")

    blob.upload_from_string.assert_called_once_with(b"<html/>", content_type="text/html")


def test_download_bytes_returns_blob_contents(fake_client: MagicMock, blob: MagicMock) -> None:
    blob.download_as_bytes.return_value = b"contents"

    assert storage.download_bytes("raw/contract.pdf") == b"contents"
    fake_client.return_value.bucket.return_value.blob.assert_called_with("raw/contract.pdf")


@pytest.mark.parametrize("present", [True, False])
def test_exists_reports_blob_presence(blob: MagicMock, present: bool) -> None:
    blob.exists.return_value = present

    assert storage.exists("raw/contract.pdf") is present
