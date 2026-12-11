from functools import lru_cache

from pydantic import AnyHttpUrl, EmailStr, PostgresDsn, RedisDsn
from pydantic.types import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LEXGUARD_",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )
    database_url: PostgresDsn = PostgresDsn(
        "postgresql+psycopg://lexguard:lexguard@localhost:5432/lexguard"
    )
    redis_url: RedisDsn = RedisDsn("redis://localhost:6379/0")
    minio_endpoint: AnyHttpUrl = AnyHttpUrl("http://localhost:9000")
    minio_bucket: str = "lexguard-contracts"

    # Secrets: no defaults, so the app refuses to start without them.
    minio_access_key: SecretStr
    minio_secret_key: SecretStr
    gemini_api_key: SecretStr

    # SEC EDGAR requires a contact in the User-Agent of every request.
    edgar_contact_name: str
    edgar_contact_email: EmailStr


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
