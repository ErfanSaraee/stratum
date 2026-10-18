"""Predictive ML Engine orchestrating XGBoost classification, latency regression, IsolationForest, and FinOps."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from app.core.config import settings
from app.core.logging import get_logger
from app.ml.feature_engineering import (
    FEATURE_COLUMNS,
    feature_extractor,
    generate_synthetic_telemetry_dataset,
)
from app.models.telemetry import LLMTier
from app.schemas.routing import (
    ModelTrainingMetricsResponse,
    PromptRoutingRequest,
    RoutingDecisionResponse,
)

logger = get_logger(__name__)

TIER_INDEX_TO_ENUM: dict[int, LLMTier] = {
    0: LLMTier.TIER_1_LOCAL_SMALL,
    1: LLMTier.TIER_2_BALANCED_FLASH,
    2: LLMTier.TIER_3_FRONTIER_REASONING,
}

TIER_RECOMMENDED_MODELS: dict[LLMTier, str] = {
    LLMTier.TIER_1_LOCAL_SMALL: "llama-3.3-8b-instruct (Self-Hosted vLLM)",
    LLMTier.TIER_2_BALANCED_FLASH: "gemini-2.5-flash / gpt-4o-mini",
    LLMTier.TIER_3_FRONTIER_REASONING: "claude-3.7-sonnet / gpt-4o",
}

TIER_COST_PER_1M_MAP: dict[LLMTier, float] = {
    LLMTier.TIER_1_LOCAL_SMALL: settings.TIER_1_COST_PER_1M_TOKENS,
    LLMTier.TIER_2_BALANCED_FLASH: settings.TIER_2_COST_PER_1M_TOKENS,
    LLMTier.TIER_3_FRONTIER_REASONING: settings.TIER_3_COST_PER_1M_TOKENS,
}


class PredictiveMLRouterEngine:
    """
    Production ML inference & training engine combining:
    1. XGBClassifier (Multi-class prompt complexity & tier routing)
    2. XGBRegressor (p95 latency prediction in milliseconds)
    3. IsolationForest + StandardScaler (Unsupervised token-abuse anomaly detection)
    """

    def __init__(self) -> None:
        self._bundle: dict[str, Any] | None = None

    @property
    def artifact_file(self) -> Path:
        """Return path to the serialized Joblib model bundle."""
        return settings.artifacts_path / "ml_router_bundle.joblib"

    def ensure_loaded(self) -> dict[str, Any]:
        """Load model bundle from disk or trigger automatic cold-start training if absent."""
        if self._bundle is not None:
            return self._bundle

        if self.artifact_file.exists():
            logger.info("Loading serialized ML model bundle from %s",
                        self.artifact_file)
            self._bundle = joblib.load(self.artifact_file)
            return self._bundle

        logger.info(
            "No existing model artifact found. Executing cold-start ML training pipeline...")
        self.train_and_persist()
        assert self._bundle is not None
        return self._bundle

    def train_and_persist(
        self,
        n_samples: int = settings.SYNTHETIC_DATASET_SIZE,
    ) -> ModelTrainingMetricsResponse:
        """Train XGBoost & IsolationForest models, evaluate metrics, and persist via Joblib."""
        df = generate_synthetic_telemetry_dataset(
            n_samples=n_samples, random_seed=settings.RANDOM_SEED
        )

        X = df[FEATURE_COLUMNS]
        y_tier = df["target_tier"].to_numpy(dtype=int)
        y_latency = df["observed_latency_ms"].to_numpy(dtype=float)

        X_train, X_test, y_tier_train, y_tier_test, y_lat_train, y_lat_test = train_test_split(
            X,
            y_tier,
            y_latency,
            test_size=0.20,
            stratify=y_tier,
            random_state=settings.RANDOM_SEED,
        )

        # 1. Train Supervised Multi-Class Tier Router (XGBClassifier)
        classifier = XGBClassifier(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=settings.RANDOM_SEED,
        )
        classifier.fit(X_train, y_tier_train)

        y_tier_pred = classifier.predict(X_test)
        y_tier_proba = classifier.predict_proba(X_test)

        acc = round(float(accuracy_score(y_tier_test, y_tier_pred)), 4)
        macro_f1 = round(
            float(f1_score(y_tier_test, y_tier_pred, average="macro")), 4)
        roc_auc = round(
            float(roc_auc_score(y_tier_test, y_tier_proba, multi_class="ovr")), 4
        )

        # 2. Train Supervised Latency Predictor (XGBRegressor)
        regressor = XGBRegressor(
            n_estimators=140,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            eval_metric="mae",
            random_state=settings.RANDOM_SEED,
        )
        regressor.fit(X_train, y_lat_train)

        y_lat_pred = regressor.predict(X_test)
        mae_ms = round(float(mean_absolute_error(y_lat_test, y_lat_pred)), 2)
        r2_val = round(float(r2_score(y_lat_test, y_lat_pred)), 4)

        # 3. Train Unsupervised Anomaly Detector (StandardScaler + IsolationForest)
        anomaly_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "isolation_forest",
                    IsolationForest(
                        n_estimators=120,
                        contamination=settings.ANOMALY_CONTAMINATION_RATE,
                        random_state=settings.RANDOM_SEED,
                    ),
                ),
            ]
        )
        anomaly_pipeline.fit(X)

        # Extract normalized XGBoost feature importances
        raw_importances = classifier.feature_importances_
        importance_map = {
            col: round(float(val), 4)
            for col, val in sorted(
                zip(FEATURE_COLUMNS, raw_importances),
                key=lambda item: item[1],
                reverse=True,
            )
        }

        version_tag = f"v1.0.{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
        trained_timestamp = datetime.now(timezone.utc)

        metrics_response = ModelTrainingMetricsResponse(
            model_version=version_tag,
            training_samples=len(df),
            classifier_accuracy=acc,
            classifier_macro_f1=macro_f1,
            classifier_roc_auc_ovr=roc_auc,
            regressor_mae_ms=mae_ms,
            regressor_r2_score=r2_val,
            feature_importances=importance_map,
            artifact_path=str(self.artifact_file),
            trained_at=trained_timestamp,
        )

        self._bundle = {
            "classifier": classifier,
            "regressor": regressor,
            "anomaly_pipeline": anomaly_pipeline,
            "baseline_features_df": X.sample(
                n=min(600, len(X)), random_state=settings.RANDOM_SEED
            ).reset_index(drop=True),
            "metrics": metrics_response.model_dump(mode="json"),
        }

        joblib.dump(self._bundle, self.artifact_file)
        logger.info(
            "Trained & saved ML bundle %s | Acc=%.4f, F1=%.4f, ROC-AUC=%.4f, Latency MAE=%.1fms, R2=%.4f",
            version_tag,
            acc,
            macro_f1,
            roc_auc,
            mae_ms,
            r2_val,
        )
        return metrics_response

    def get_current_metrics(self) -> ModelTrainingMetricsResponse:
        """Return evaluation metrics of the currently active ML model bundle."""
        bundle = self.ensure_loaded()
        return ModelTrainingMetricsResponse(**bundle["metrics"])

    def get_baseline_dataframe(self) -> pd.DataFrame:
        """Return reference training feature distribution for PSI Data Drift comparisons."""
        bundle = self.ensure_loaded()
        return bundle["baseline_features_df"]

    def predict_route(
        self,
        request: PromptRoutingRequest,
        telemetry_id: str | None = None,
    ) -> RoutingDecisionResponse:
        """Execute sub-3ms feature extraction, XGBoost tier routing, latency prediction, and FinOps audit."""
        bundle = self.ensure_loaded()
        classifier: XGBClassifier = bundle["classifier"]
        regressor: XGBRegressor = bundle["regressor"]
        anomaly_pipeline: Pipeline = bundle["anomaly_pipeline"]

        features = feature_extractor.extract_features(
            prompt=request.prompt,
            expected_output_tokens=request.expected_output_tokens,
            latency_sla_ms=request.latency_sla_ms,
        )
        domain_category = feature_extractor.classify_domain(features)
        X_row = feature_extractor.to_dataframe(features)

        # 1. XGBoost Multi-Class Tier Prediction
        proba_vec = classifier.predict_proba(X_row)[0]
        pred_idx = int(np.argmax(proba_vec))
        selected_tier = TIER_INDEX_TO_ENUM[pred_idx]
        confidence = round(float(proba_vec[pred_idx]), 4)

        tier_probabilities = {
            TIER_INDEX_TO_ENUM[idx].value: round(float(prob), 4)
            for idx, prob in enumerate(proba_vec)
        }

        # 2. XGBoost Latency Prediction
        pred_latency_ms = round(
            float(max(regressor.predict(X_row)[0], 65.0)), 2)
        sla_compliant = pred_latency_ms <= request.latency_sla_ms

        # 3. IsolationForest Unsupervised Anomaly Detection
        iso_pred = int(anomaly_pipeline.predict(X_row)
                       [0])  # -1 = anomaly, 1 = normal
        decision_score = round(
            float(anomaly_pipeline.decision_function(X_row)[0]), 4)
        is_anomaly = iso_pred == -1

        # 4. FinOps Cost Accounting (USD)
        total_tokens = features.estimated_input_tokens + features.expected_output_tokens
        selected_rate = TIER_COST_PER_1M_MAP[selected_tier]
        frontier_rate = TIER_COST_PER_1M_MAP[LLMTier.TIER_3_FRONTIER_REASONING]

        est_cost_usd = round((total_tokens / 1_000_000.0) * selected_rate, 6)
        baseline_cost_usd = round(
            (total_tokens / 1_000_000.0) * frontier_rate, 6)
        cost_saved_usd = round(max(baseline_cost_usd - est_cost_usd, 0.0), 6)
        savings_pct = (
            round((cost_saved_usd / baseline_cost_usd) * 100.0, 2)
            if baseline_cost_usd > 0
            else 0.0
        )

        return RoutingDecisionResponse(
            telemetry_id=telemetry_id or str(uuid.uuid4()),
            domain_category=domain_category,
            selected_tier=selected_tier,
            recommended_model_name=TIER_RECOMMENDED_MODELS[selected_tier],
            routing_confidence=confidence,
            tier_probabilities=tier_probabilities,
            predicted_latency_ms=pred_latency_ms,
            sla_compliant=sla_compliant,
            is_anomaly=is_anomaly,
            anomaly_score=decision_score,
            estimated_cost_usd=est_cost_usd,
            baseline_frontier_cost_usd=baseline_cost_usd,
            cost_saved_usd=cost_saved_usd,
            savings_percentage=savings_pct,
            extracted_features=features,
        )


ml_router_engine = PredictiveMLRouterEngine()
