"""Real-time prompt feature engineering and synthetic MLOps telemetry dataset generation."""

import re
import numpy as np
import pandas as pd

from app.core.config import settings
from app.schemas.routing import ExtractedFeaturesSchema

# Ordered list of the 8 numerical features consumed by XGBoost and IsolationForest
FEATURE_COLUMNS: list[str] = [
    "char_length",
    "word_count",
    "estimated_input_tokens",
    "expected_output_tokens",
    "code_syntax_density",
    "math_logic_keyword_density",
    "structural_nesting_score",
    "latency_sla_ms",
]

_CODE_PATTERNS = re.compile(
    r"\b(def|async|await|class|import|from|return|yield|SELECT|INSERT|UPDATE|JOIN|WHERE|"
    r"kubectl|docker|fastapi|sqlalchemy|pydantic|pytest|function|const|let|var)\b|"
    r"[{}\[\]() equal_to=>;]|```",
    re.IGNORECASE,
)

_MATH_LOGIC_PATTERNS = re.compile(
    r"\b(prove|theorem|complexity|amortized|big-o|o\(n\)|o\(1\)|o\(log|gradient|matrix|"
    r"eigenvalue|stochastic|bayesian|probability|optimize|differential|integral|heuristic|"
    r"distributed|consensus|deadlock|race condition|architecture)\b",
    re.IGNORECASE,
)


class PromptFeatureExtractor:
    """Extracts deterministic 8-dimensional numeric feature vectors from raw text prompts in <1ms."""

    @staticmethod
    def extract_features(
        prompt: str,
        expected_output_tokens: int = 450,
        latency_sla_ms: float = 2500.0,
    ) -> ExtractedFeaturesSchema:
        """Compute structural, syntactic, and token-budget features for a single prompt."""
        clean_text = prompt.strip()
        char_len = float(max(len(clean_text), 1))
        words = clean_text.split()
        word_cnt = float(max(len(words), 1))

        # Standard heuristic: ~1.35 tokens per English/technical word + punctuation overhead
        est_input_tokens = float(
            max(int(word_cnt * 1.35 + char_len * 0.05), 1))

        code_matches = len(_CODE_PATTERNS.findall(clean_text))
        code_density = float(min(code_matches / word_cnt, 1.0))

        math_matches = len(_MATH_LOGIC_PATTERNS.findall(clean_text))
        math_density = float(min(math_matches / word_cnt, 1.0))

        newline_count = clean_text.count("\n")
        code_block_count = clean_text.count("```")
        bracket_count = sum(clean_text.count(ch) for ch in "{}[]()")
        nesting_raw = (newline_count * 0.15) + \
            (code_block_count * 1.2) + (bracket_count * 0.08)
        structural_score = float(
            min(nesting_raw / max(word_cnt * 0.25, 1.0), 1.0))

        return ExtractedFeaturesSchema(
            char_length=round(char_len, 2),
            word_count=round(word_cnt, 2),
            estimated_input_tokens=round(est_input_tokens, 2),
            expected_output_tokens=float(expected_output_tokens),
            code_syntax_density=round(code_density, 4),
            math_logic_keyword_density=round(math_density, 4),
            structural_nesting_score=round(structural_score, 4),
            latency_sla_ms=round(float(latency_sla_ms), 2),
        )

    @staticmethod
    def classify_domain(features: ExtractedFeaturesSchema) -> str:
        """Assign a human-readable technical domain category based on extracted feature densities."""
        if features.code_syntax_density >= 0.18 or features.structural_nesting_score >= 0.45:
            return "software_engineering_and_code"
        if features.math_logic_keyword_density >= 0.10:
            return "algorithms_and_system_design"
        if features.estimated_input_tokens >= 350:
            return "long_context_rag_synthesis"
        return "general_chat_and_summarization"

    @classmethod
    def to_dataframe(cls, features: ExtractedFeaturesSchema) -> pd.DataFrame:
        """Convert an ExtractedFeaturesSchema instance into a single-row Pandas DataFrame."""
        row_dict = {col: getattr(features, col) for col in FEATURE_COLUMNS}
        return pd.DataFrame([row_dict], columns=FEATURE_COLUMNS)


def generate_synthetic_telemetry_dataset(
    n_samples: int = settings.SYNTHETIC_DATASET_SIZE,
    random_seed: int = settings.RANDOM_SEED,
) -> pd.DataFrame:
    """
    Generate a realistic, reproducible MLOps telemetry dataset (Pandas DataFrame)
    representing 3 LLM complexity tiers, latency profiles, and 4% anomalous traffic.

    Target Tier Encoding:
      0 -> TIER_1_LOCAL_SMALL
      1 -> TIER_2_BALANCED_FLASH
      2 -> TIER_3_FRONTIER_REASONING
    """
    rng = np.random.default_rng(random_seed)

    # Split samples across Tier 1 (38%), Tier 2 (40%), Tier 3 (18%), and Anomalies (4%)
    n_anom = max(int(n_samples * settings.ANOMALY_CONTAMINATION_RATE), 20)
    n_normal = n_samples - n_anom
    n_t1 = int(n_normal * 0.40)
    n_t2 = int(n_normal * 0.40)
    n_t3 = n_normal - n_t1 - n_t2

    def _build_regime(
        count: int,
        word_range: tuple[int, int],
        out_token_range: tuple[int, int],
        code_beta: tuple[float, float],
        math_beta: tuple[float, float],
        struct_beta: tuple[float, float],
        sla_range: tuple[float, float],
        tier_label: int,
    ) -> pd.DataFrame:
        words = rng.integers(
            word_range[0], word_range[1], size=count).astype(float)
        chars = np.round(words * rng.uniform(5.2, 6.8, size=count), 1)
        in_tokens = np.round(words * 1.35 + chars * 0.05, 1)
        out_tokens = rng.integers(
            out_token_range[0], out_token_range[1], size=count).astype(float)
        code_dens = np.round(
            rng.beta(code_beta[0], code_beta[1], size=count), 4)
        math_dens = np.round(
            rng.beta(math_beta[0], math_beta[1], size=count), 4)
        struct_score = np.round(
            rng.beta(struct_beta[0], struct_beta[1], size=count), 4)
        sla_ms = np.round(rng.uniform(
            sla_range[0], sla_range[1], size=count), 1)

        # Realistic latency formula (ms) driven by token volume, tier complexity, and noise
        base_latency = 180.0 + (tier_label * 420.0)
        token_latency = (in_tokens * 0.45) + \
            (out_tokens * (1.1 + tier_label * 0.85))
        complexity_penalty = (code_dens * 380.0) + (math_dens * 450.0)
        noise = rng.normal(0.0, 45.0, size=count)
        latency_ms = np.clip(base_latency + token_latency +
                             complexity_penalty + noise, 95.0, 25000.0)

        return pd.DataFrame(
            {
                "char_length": chars,
                "word_count": words,
                "estimated_input_tokens": in_tokens,
                "expected_output_tokens": out_tokens,
                "code_syntax_density": code_dens,
                "math_logic_keyword_density": math_dens,
                "structural_nesting_score": struct_score,
                "latency_sla_ms": sla_ms,
                "target_tier": tier_label,
                "observed_latency_ms": np.round(latency_ms, 2),
                "is_synthetic_anomaly": 0,
            }
        )

    # Regime 0: Tier 1 (Simple chat, short greetings, basic classification)
    df_t1 = _build_regime(
        n_t1,
        word_range=(4, 45),
        out_token_range=(32, 220),
        code_beta=(1.1, 18.0),
        math_beta=(1.1, 20.0),
        struct_beta=(1.2, 12.0),
        sla_range=(400.0, 1800.0),
        tier_label=0,
    )

    # Regime 1: Tier 2 (Standard summarization, moderate RAG, business emails)
    df_t2 = _build_regime(
        n_t2,
        word_range=(40, 220),
        out_token_range=(180, 750),
        code_beta=(2.0, 8.5),
        math_beta=(1.8, 9.5),
        struct_beta=(2.5, 6.0),
        sla_range=(1200.0, 3500.0),
        tier_label=1,
    )

    # Regime 2: Tier 3 (Complex Python/SQL code generation, distributed systems, math proofs)
    df_t3 = _build_regime(
        n_t3,
        word_range=(35, 480),
        out_token_range=(450, 2400),
        code_beta=(5.5, 3.2),
        math_beta=(4.8, 3.8),
        struct_beta=(5.2, 2.8),
        sla_range=(2200.0, 9000.0),
        tier_label=2,
    )

    # Regime 3: Anomalous traffic (Token-stuffing attacks, extreme output requests, malformed payloads)
    df_anom = _build_regime(
        n_anom,
        word_range=(1200, 3500),
        out_token_range=(4096, 8192),
        code_beta=(8.5, 1.2),
        math_beta=(8.0, 1.5),
        struct_beta=(9.0, 1.1),
        sla_range=(150.0, 400.0),  # Impossible SLA with massive token load
        tier_label=2,
    )
    df_anom["is_synthetic_anomaly"] = 1

    combined_df = pd.concat([df_t1, df_t2, df_t3, df_anom], ignore_index=True)
    # Shuffle rows deterministically
    return combined_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)


feature_extractor = PromptFeatureExtractor()
