import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import BaseSettings

from lexguard.config import (
    BaseConfigSettings,
    EdgarSettings,
    GCSSettings,
    GeminiSettings,
    PostgresSettings,
    RedisSettings,
    Settings,
    get_settings,
)

SETTINGS_CLASSES: list[type[BaseSettings]] = [
    BaseConfigSettings,
    PostgresSettings,
    RedisSettings,
    GCSSettings,
    GeminiSettings,
    EdgarSettings,
    Settings,
]
PREFIXES = ("POSTGRES__", "REDIS__", "GCS__", "GEMINI__", "EDGAR__")
TOP_LEVEL = ("APP_NAME", "APP_VERSION", "ENVIRONMENT", "DEBUG", "DATA_DIR")

FAKE_ENV = {
    "GEMINI__API_KEY": "fake-gemini-key",
    "EDGAR__CONTACT_NAME": "Test User",
    "EDGAR__CONTACT_EMAIL": "test@example.com",
    "POSTGRES__PASSWORD": "fake-pg-password",
    "REDIS__PASSWORD": "fake-redis-password",
}
SECRET_VALUES = ["fake-gemini-key", "fake-pg-password", "fake-redis-password"]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Run every test in an empty folder, with only the fake variables set.

    config.py also reads the project's .env by absolute path, so each settings
    class is pointed at ./.env only (inside tmp_path) and the real .env is never read.
    Matching variables already set in your shell are removed, so the tests behave
    the same on every machine.
    """
    monkeypatch.chdir(tmp_path)
    for cls in SETTINGS_CLASSES:
        monkeypatch.setitem(cls.model_config, "env_file", ".env")
    for name in list(os.environ):
        if name.upper().startswith(PREFIXES) or name.upper() in TOP_LEVEL:
            monkeypatch.delenv(name)
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_loads_values_from_environment() -> None:
    settings = Settings()

    assert settings.gemini.api_key.get_secret_value() == "fake-gemini-key"
    assert settings.edgar.contact_name == "Test User"
    assert settings.edgar.contact_email == "test@example.com"
    assert settings.edgar.user_agent == "Test User test@example.com"


def test_infrastructure_defaults_are_local() -> None:
    settings = Settings()

    assert settings.postgres.host == "localhost"
    assert settings.postgres.port == 5432
    assert settings.redis.host == "localhost"
    assert settings.redis.port == 6379
    assert settings.gcs.bucket == "lexguard-contracts"
    assert settings.gcs.credentials_path is None


def test_urls_are_built_from_parts() -> None:
    settings = Settings()

    assert settings.postgres.database_url == (
        "postgresql+psycopg://lexguard:fake-pg-password@localhost:5432/lexguard"
    )
    assert settings.redis.url == "redis://:fake-redis-password@localhost:6379/0"


def test_redis_url_without_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDIS__PASSWORD")

    assert Settings().redis.url == "redis://localhost:6379/0"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS__HOST", "cache.internal")
    monkeypatch.setenv("REDIS__PORT", "6380")
    monkeypatch.setenv("GCS__BUCKET", "other-bucket")
    monkeypatch.setenv("ENVIRONMENT", "production")

    settings = Settings()

    assert settings.redis.url.endswith("@cache.internal:6380/0")
    assert settings.gcs.bucket == "other-bucket"
    assert settings.environment == "production"


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("GEMINI__API_KEY", "api_key"),
        ("EDGAR__CONTACT_NAME", "contact_name"),
        ("EDGAR__CONTACT_EMAIL", "contact_email"),
    ],
)
def test_missing_required_value_fails(
    monkeypatch: pytest.MonkeyPatch, name: str, field: str
) -> None:
    monkeypatch.delenv(name)

    with pytest.raises(ValidationError, match=field):
        Settings()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EDGAR__CONTACT_EMAIL", "not-an-email"),
        ("POSTGRES__PORT", "not-a-port"),
        ("REDIS__PORT", "not-a-port"),
        ("ENVIRONMENT", "qa"),
        ("GCS__CREDENTIALS_PATH", "/does/not/exist.json"),
    ],
)
def test_malformed_value_fails(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_existing_credentials_file_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_file = tmp_path / "sa-key.json"
    key_file.write_text("{}")
    monkeypatch.setenv("GCS__CREDENTIALS_PATH", str(key_file))

    assert Settings().gcs.credentials_path == key_file


def test_secrets_are_hidden_when_printed() -> None:
    settings = Settings()

    for rendered in (str(settings), repr(settings), settings.model_dump_json()):
        for secret in SECRET_VALUES:
            assert secret not in rendered


def test_reads_dotenv_file_but_environment_wins(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GCS__BUCKET=bucket-from-file\nGEMINI__API_KEY=key-from-file\n")

    settings = Settings()

    assert settings.gcs.bucket == "bucket-from-file"
    assert settings.gemini.api_key.get_secret_value() == "fake-gemini-key"


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_settings_are_read_only() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.debug = True  # type: ignore[misc]
    with pytest.raises(ValidationError):
        settings.gcs.bucket = "changed"  # type: ignore[misc]
