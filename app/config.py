"""Application settings, read from environment variables and an optional .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # provider:model, where provider is google_genai or anthropic.
    llm_model: str = "google_genai:gemini-3.5-flash-lite"
    llm_small_model: str = ""  # For routing and summaries. Empty means llm_model.
    llm_temperature: float | None = None  # None keeps the provider's default.
    llm_timeout_s: float = 60

    google_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_tracing: bool = False
    langsmith_project: str = "data-analysis-agent"

    postgres_user: str = "analyst"
    postgres_password: SecretStr = SecretStr("analyst")
    postgres_reader_user: str = "shop_reader"
    postgres_reader_password: SecretStr = SecretStr("shop_reader")
    postgres_personal_user: str = "shop_personal_reader"
    postgres_personal_password: SecretStr = SecretStr("shop_personal_reader")
    postgres_audit_user: str = "shop_auditor"
    postgres_audit_password: SecretStr = SecretStr("shop_auditor")
    postgres_db: str = "shop"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    redis_host: str = "localhost"
    redis_port: int = 6379

    upload_dir: Path = Path("uploads")
    output_dir: Path = Path("outputs")
    artifact_dir: Path = Path("artifacts")
    model_cache_dir: Path = Path.home() / ".cache" / "fastembed"

    artifact_ttl_hours: float = Field(24, gt=0)
    session_retention_days: float = Field(30, gt=0)
    context_budget_tokens: int = Field(24_000, ge=8_000)

    session_max_tool_calls: int = Field(75, gt=0)
    session_max_tokens: int = Field(1_000_000, gt=0)
    session_max_rows: int = Field(100_000, gt=0)
    session_max_cost_usd: float = Field(2, gt=0)
    price_input_per_mtok: float = Field(0, ge=0)
    price_output_per_mtok: float = Field(0, ge=0)

    api_url: str = "http://127.0.0.1:8000"
    login_days: float = Field(7, gt=0)
    requests_per_minute: int = Field(240, gt=0)
    questions_per_hour: int = Field(30, gt=0)
    turn_timeout_s: int = Field(900, ge=60)
    review_timeout_s: int = Field(300, ge=1)
    upload_max_files: int = Field(20, gt=0)

    @property
    def database_url(self) -> URL:
        """Owner connection, for setup and app state. Its string form masks the password."""
        return self._postgres_url(self.postgres_user, self.postgres_password)

    @property
    def readonly_database_url(self) -> URL:
        """Connection for the agent's tools. The role can only SELECT."""
        return self._postgres_url(self.postgres_reader_user, self.postgres_reader_password)

    @property
    def personal_database_url(self) -> URL:
        """Connection for approved queries on personal data. Also SELECT only."""
        return self._postgres_url(self.postgres_personal_user, self.postgres_personal_password)

    @property
    def audit_database_url(self) -> URL:
        """Connection that can only add rows to the audit log."""
        return self._postgres_url(self.postgres_audit_user, self.postgres_audit_password)

    def _postgres_url(self, user: str, password: SecretStr) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=user,
            password=password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    @property
    def small_model(self) -> str:
        return self.llm_small_model or self.llm_model

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/0"


@lru_cache
def get_settings() -> Settings:
    return Settings()
