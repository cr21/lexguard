import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from lexguard.config import Settings, get_settings

FAKE_ENV = {
    "LEXGUARD_MINIO_ACCESS_KEY": "fake-access-key",
    "LEXGUARD_MINIO_SECRET_KEY": "fake-minio-secret",
    "LEXGUARD_GEMINI_API_KEY": "fake-gemini-key",
    "LEXGUARD_EDGAR_CONTACT_NAME": "Test User",
    "LEXGUARD_EDGAR_CONTACT_EMAIL": "test@example.com",
}
SECRET_VALUES = ["fake-access-key", "fake-minio-secret", "fake-gemini-key"]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Run every test in an empty folder, with only the fake LEXGUARD_* variables set.

    The settings read `.env` from the current folder, so moving into tmp_path means
    the real `.env` is never read. Any LEXGUARD_* variable already set in your shell
    is removed, so the tests behave the same on every machine.
    """
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("LEXGUARD_"):
            monkeypatch.delenv(name)
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_loads_values_from_environment() -> None:
    settings = Settings()

    assert settings.minio_access_key.get_secret_value() == "fake-access-key"
    assert settings.minio_secret_key.get_secret_value() == "fake-minio-secret"
    assert settings.gemini_api_key.get_secret_value() == "fake-gemini-key"
    assert settings.edgar_contact_name == "Test User"
    assert settings.edgar_contact_email == "test@example.com"


def test_infrastructure_defaults_are_local() -> None:
    settings = Settings()

    assert settings.database_url.hosts()[0]["host"] == "localhost"
    assert settings.redis_url.host == "localhost"
    assert settings.redis_url.port == 6379
    assert settings.minio_endpoint.port == 9000


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEXGUARD_REDIS_URL", "redis://cache.internal:6380/1")

    assert Settings().redis_url.host == "cache.internal"


@pytest.mark.parametrize(
    "name",
    [
        "LEXGUARD_MINIO_ACCESS_KEY",
        "LEXGUARD_MINIO_SECRET_KEY",
        "LEXGUARD_GEMINI_API_KEY",
        "LEXGUARD_EDGAR_CONTACT_NAME",
        "LEXGUARD_EDGAR_CONTACT_EMAIL",
    ],
)
def test_missing_required_value_fails(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.delenv(name)

    with pytest.raises(ValidationError, match=name.removeprefix("LEXGUARD_").lower()):
        Settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LEXGUARD_EDGAR_CONTACT_EMAIL", "not-an-email"),
        ("LEXGUARD_DATABASE_URL", "localhost:5432"),
        ("LEXGUARD_REDIS_URL", "http://localhost:6379"),
    ],
)
def test_malformed_value_fails(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_secrets_are_hidden_when_printed() -> None:
    settings = Settings()

    for rendered in (str(settings), repr(settings), settings.model_dump_json()):
        for secret in SECRET_VALUES:
            assert secret not in rendered


def test_reads_dotenv_file_but_environment_wins(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "LEXGUARD_MINIO_BUCKET=bucket-from-file\nLEXGUARD_GEMINI_API_KEY=key-from-file\n"
    )

    settings = Settings()

    assert settings.minio_bucket == "bucket-from-file"
    assert settings.gemini_api_key.get_secret_value() == "fake-gemini-key"


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_settings_are_read_only() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.minio_bucket = "changed"  # type: ignore[misc]
