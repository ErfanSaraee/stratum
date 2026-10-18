"""FastAPI application entrypoint for the Predictive ML LLM Router & FinOps Gateway."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.endpoints import router as api_v1_router
from app.core.config import settings
from app.core.logging import get_logger, setup_logging
from app.db.session import engine, init_db
from app.ml.router_engine import ml_router_engine

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize database tables and warm up the XGBoost & IsolationForest model bundle."""
    logger.info("Starting %s in '%s' mode...",
                settings.APP_NAME, settings.APP_ENV)
    await init_db()
    ml_router_engine.ensure_loaded()
    yield
    logger.info("Shutting down %s...", settings.APP_NAME)
    await engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production MLOps & FinOps Gateway powered by XGBoost (multi-class complexity routing & "
        "p95 latency regression), Scikit-Learn IsolationForest (token-abuse anomaly detection), "
        "Population Stability Index (PSI) Data Drift monitoring, and FastMCP."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    api_v1_router,
    prefix=settings.API_V1_PREFIX,
    tags=["MLOps LLM Router, FinOps & Drift Observability"],
)


@app.get("/health", tags=["Diagnostics"], summary="Service readiness and active ML model healthcheck")
async def healthcheck() -> dict[str, Any]:
    """Return service health status and loaded XGBoost model version."""
    metrics = ml_router_engine.get_current_metrics()
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "active_ml_model_version": metrics.model_version,
        "classifier_roc_auc": metrics.classifier_roc_auc_ovr,
        "regressor_r2_score": metrics.regressor_r2_score,
        "mcp_enabled": True,
    }
