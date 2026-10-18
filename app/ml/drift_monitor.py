"""Population Stability Index (PSI) Data Drift monitoring engine for production MLOps."""

from datetime import datetime, timezone
import numpy as np
import pandas as pd

from app.core.config import settings
from app.core.logging import get_logger
from app.ml.feature_engineering import FEATURE_COLUMNS
from app.models.telemetry import DriftStatus
from app.schemas.routing import DriftReportResponse, FeatureDriftDetail

logger = get_logger(__name__)


class DataDriftMonitor:
    """Computes feature-level and aggregate Population Stability Index (PSI) drift scores."""

    @staticmethod
    def compute_feature_psi(
        baseline: np.ndarray,
        current: np.ndarray,
        bins: int = 10,
    ) -> float:
        """
        Calculate Population Stability Index (PSI) between baseline training distribution
        and current production telemetry distribution using quantile bucketing.
        """
        if len(baseline) < 5 or len(current) < 5:
            return 0.0

        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.percentile(baseline, quantiles)
        bin_edges = np.unique(bin_edges)

        if len(bin_edges) <= 2:
            return 0.0

        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
        current_counts, _ = np.histogram(current, bins=bin_edges)

        # Apply Laplace epsilon smoothing to avoid division by zero or log(0)
        eps = 1e-4
        p = np.clip(baseline_counts / max(len(baseline), 1), eps, 1.0)
        q = np.clip(current_counts / max(len(current), 1), eps, 1.0)

        psi_value = float(np.sum((p - q) * np.log(p / q)))
        return round(max(psi_value, 0.0), 4)

    @classmethod
    def classify_psi(cls, psi_score: float) -> DriftStatus:
        """Classify PSI value into standardized MLOps drift severity tiers."""
        if psi_score >= settings.PSI_DRIFT_CRITICAL_THRESHOLD:
            return DriftStatus.CRITICAL_DRIFT
        if psi_score >= settings.PSI_DRIFT_WARNING_THRESHOLD:
            return DriftStatus.MODERATE_DRIFT
        return DriftStatus.HEALTHY

    @classmethod
    def evaluate_drift(
        cls,
        baseline_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> DriftReportResponse:
        """Compare baseline training features against recent production or simulated telemetry."""
        breakdown: list[FeatureDriftDetail] = []
        psi_scores: list[float] = []

        for col in FEATURE_COLUMNS:
            base_arr = baseline_df[col].to_numpy(dtype=float)
            curr_arr = current_df[col].to_numpy(dtype=float)

            psi_val = cls.compute_feature_psi(base_arr, curr_arr)
            status = cls.classify_psi(psi_val)
            psi_scores.append(psi_val)

            breakdown.append(
                FeatureDriftDetail(
                    feature_name=col,
                    psi_score=psi_val,
                    baseline_mean=round(float(np.mean(base_arr)), 3),
                    current_mean=round(float(np.mean(curr_arr)), 3),
                    drift_status=status,
                )
            )

        overall_psi = round(float(np.mean(psi_scores)),
                            4) if psi_scores else 0.0
        overall_status = cls.classify_psi(overall_psi)
        retrain_needed = overall_status == DriftStatus.CRITICAL_DRIFT or any(
            item.drift_status == DriftStatus.CRITICAL_DRIFT for item in breakdown
        )

        logger.info(
            "PSI Drift Evaluation complete: samples=%d, overall_psi=%.4f, status=%s",
            len(current_df),
            overall_psi,
            overall_status.value,
        )

        return DriftReportResponse(
            evaluated_samples=len(current_df),
            overall_psi_score=overall_psi,
            overall_status=overall_status,
            retraining_recommended=retrain_needed,
            feature_drift_breakdown=breakdown,
            generated_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def simulate_production_window(
        baseline_df: pd.DataFrame,
        inject_severe_drift: bool = False,
        n_samples: int = 300,
    ) -> pd.DataFrame:
        """
        Generate a production traffic window for drift evaluation when live DB logs are sparse
        or when testing MLOps drift alerting in the dashboard.
        """
        rng = np.random.default_rng(99 if inject_severe_drift else 42)
        sampled = baseline_df[FEATURE_COLUMNS].sample(
            n=min(n_samples, len(baseline_df)),
            replace=True,
            random_state=99 if inject_severe_drift else 42,
        ).copy()

        if not inject_severe_drift:
            # Slight natural noise (Healthy regime: PSI < 0.05)
            for col in FEATURE_COLUMNS:
                sampled[col] = sampled[col] * \
                    rng.uniform(0.97, 1.03, size=len(sampled))
            return sampled.reset_index(drop=True)

        # Covariate shift simulation: surge in long-context code & reasoning prompts
        sampled["char_length"] = sampled["char_length"] * \
            rng.uniform(2.4, 3.5, size=len(sampled))
        sampled["word_count"] = sampled["word_count"] * \
            rng.uniform(2.3, 3.4, size=len(sampled))
        sampled["estimated_input_tokens"] = sampled["estimated_input_tokens"] * rng.uniform(
            2.5, 3.8, size=len(sampled)
        )
        sampled["expected_output_tokens"] = sampled["expected_output_tokens"] * rng.uniform(
            1.8, 2.9, size=len(sampled)
        )
        sampled["code_syntax_density"] = np.clip(
            sampled["code_syntax_density"] +
            rng.uniform(0.28, 0.52, size=len(sampled)), 0.0, 1.0
        )
        sampled["math_logic_keyword_density"] = np.clip(
            sampled["math_logic_keyword_density"] +
            rng.uniform(0.22, 0.45, size=len(sampled)),
            0.0,
            1.0,
        )
        return sampled.reset_index(drop=True)


drift_monitor = DataDriftMonitor()
