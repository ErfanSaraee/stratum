"""Centralized Pydantic v2 configuration for ML routing, FinOps pricing, and Drift thresholds."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    APP_NAME: str = "Predictive ML LLM Router & FinOps Gateway"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "staging",
                     "production", "testing"] = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Database ---
    DATABASE_URL: str = "sqlite+aiosqlite:///./ml_router_telemetry.db"

    # --- ML Pipeline & Drift Settings ---
    MODEL_ARTIFACTS_DIR: str = "./artifacts"
    SYNTHETIC_DATASET_SIZE: int = 2500
    RANDOM_SEED: int = 42
    ANOMALY_CONTAMINATION_RATE: float = 0.04
    PSI_DRIFT_WARNING_THRESHOLD: float = 0.10
    PSI_DRIFT_CRITICAL_THRESHOLD: float = 0.25

    # --- FinOps Pricing (USD per 1,000,000 tokens) ---
    # Local / Small model (e.g., Llama-3.3-8B)
    TIER_1_COST_PER_1M_TOKENS: float = 0.10
    # Mid-tier Flash model (e.g., GPT-4o-mini / Gemini Flash)
    TIER_2_COST_PER_1M_TOKENS: float = 0.60
    # Frontier Reasoning model (e.g., GPT-4o / Claude Sonnet)
    TIER_3_COST_PER_1M_TOKENS: float = 10.00

    @property
    def artifacts_path(self) -> Path:
        """Ensure the model artifacts directory exists and return its Path object."""
        path = Path(self.MODEL_ARTIFACTS_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()


settings = get_settings()
