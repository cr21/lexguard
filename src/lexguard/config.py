from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import EmailStr, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/lexguard/config.py -> project root is three levels up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
ENV_FILES = (".env", str(ENV_FILE_PATH))


class BaseConfigSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        extra="ignore",
        frozen=True,
        env_nested_delimiter="__",
        case_sensitive=False,
    )


class PostgresSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_prefix="POSTGRES__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "localhost"
    port: int = 5432
    user: str = "lexguard"
    password: SecretStr = SecretStr("lexguard")
    db: str = "lexguard"
    driver: str = "postgresql+psycopg"
    echo_sql: bool = False
    pool_size: int = 10
    max_overflow: int = 0

    @property
    def database_url(self) -> str:
        return (
            f"{self.driver}://{self.user}:{self.password.get_secret_value()}"
            f"@{self.host}:{self.port}/{self.db}"
        )


class RedisSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_prefix="REDIS__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    host: str = "localhost"
    port: int = 6379
    password: SecretStr = SecretStr("")
    db: int = 0
    decode_responses: bool = True
    socket_timeout: int = 30
    socket_connect_timeout: int = 30
    ttl_hours: int = 6

    @property
    def url(self) -> str:
        pw = self.password.get_secret_value()
        auth = f":{pw}@" if pw else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


class GCSSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_prefix="GCS__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    bucket: str = "lexguard-contracts"
    project_id: str | None = None
    # Path to a service-account JSON key. Leave unset to use Application
    # Default Credentials (`gcloud auth application-default login`).
    credentials_path: Path | None = None
    raw_prefix: str = "raw/"  # Object-key prefix for raw downloaded documents

    @field_validator("credentials_path")
    @classmethod
    def validate_credentials_path(cls, v: Path | None) -> Path | None:
        if v is not None and not v.is_file():
            raise ValueError(f"GCS credentials file not found: {v}")
        return v


class GeminiSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_prefix="GEMINI__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # No default: the app refuses to start without it.
    api_key: SecretStr
    model: str = "gemini-2.5-flash"
    timeout_seconds: int = 60


class EdgarSettings(BaseConfigSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_prefix="EDGAR__",
        extra="ignore",
        frozen=True,
        case_sensitive=False,
    )

    # SEC EDGAR requires a contact in the User-Agent of every request.
    contact_name: str
    contact_email: EmailStr
    base_url: str = "https://data.sec.gov"
    rate_limit_per_second: float = 10.0  # SEC fair-access limit
    timeout_seconds: int = 30

    @property
    def user_agent(self) -> str:
        return f"{self.contact_name} {self.contact_email}"


class Settings(BaseConfigSettings):
    app_name: str = "lexguard"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    data_dir: Path = PROJECT_ROOT / "data"

    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    gcs: GCSSettings = Field(default_factory=GCSSettings)
    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    edgar: EdgarSettings = Field(default_factory=EdgarSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
