"""Application configuration with environment variables."""
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings and environment configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Humanize IA"
    app_version: str = "1.0.0"
    debug: bool = False
    api_prefix: str = "/api/v1"

    # Security
    secret_key: str = Field(default="change-me-in-production-please")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # JWT RSA Keys
    jwt_public_key: str = Field(default="")  # RSA public key for JWT validation
    jwt_algorithm: str = "RS256"  # RSA algorithm
    
    # IA Service Token for Java communication
    ia_token: str = Field(default="eyJhbGciOiJIUzUxMiJ9.eyJpc3MiOiJodW1haW56ZS1kYXNoIiwiYXVkIjpbImh1bWFpbnplLWNsaWVudHMiXSwic3ViIjoiSUEiLCJpYXQiOjE3NjM3NTYwODUsImV4cCI6MTc2Mzc2MzI4NSwidGVhbUlkIjoyLCJ0ZWFtVGFnIjoiSUEiLCJyb2xlcyI6WyJST0xFX0lBIl19.NiOpKqfLFB66kxmcyJ65mrN3_We9K3ZwmmwXUM_dw2iLIjgn6WepdMHWzs4Qnm0TfTnHk_gox5EZlzBbT-iclw")  # Bearer token for IA -> Java requests
    ia_team_tag: str = Field(default="IA")  # Team tag for IA service

    # Database
    database_url: str = "sqlite:///./humanize_ia.db"

    # External Services
    dotnet_base_url: str = "http://localhost:5000"
    iot_base_url: str = "http://localhost:5001"
    java_base_url: str = "http://localhost:8081"

    # OpenTelemetry
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:8081/v1/traces"
    otel_service_name: str = "humanize-ia"
    otel_export_timeout: int = 30000

    # OpenAI
    openai_api_key: str = Field(default="")
    openai_model: str = "gpt-4-turbo-preview"
    openai_max_tokens: int = 1000
    openai_temperature: float = 0.3

    # ML Configuration
    prophet_changepoint_prior_scale: float = 0.05
    prophet_seasonality_mode: str = "multiplicative"
    isolation_forest_contamination: float = 0.1
    drift_threshold: float = 0.15
    confidence_threshold: float = 0.75

    # Auto-Retrain
    retrain_cooldown_hours: int = 24
    retrain_drift_threshold: float = 0.20
    retrain_confidence_threshold: float = 0.70

    # MLflow
    mlflow_tracking_uri: str = "sqlite:///./mlruns.db"
    mlflow_experiment_name: str = "humanize-ia"

    # Retry Configuration
    http_retry_attempts: int = 3
    http_retry_wait_min: int = 1
    http_retry_wait_max: int = 10

    # Admin Users (comma-separated usernames)
    admin_users: str = "admin,root"

    def is_admin(self, username: str) -> bool:
        """Check if username is in admin list."""
        return username in [u.strip() for u in self.admin_users.split(",")]


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()