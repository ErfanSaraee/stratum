# ML LLM Router & PSI Drift Prototype

**Offline machine-learning prototype for LLM tier routing, p95 latency regression, anomaly flagging, and Population Stability Index (PSI) covariate-shift monitoring** — built with `XGBoost`, `Scikit-Learn`, async `FastAPI`, `FastMCP`, and `Streamlit`.

`Python 3.11+` · `XGBoost` · `Scikit-Learn` · `FastAPI` · `SQLAlchemy 2.0 (Async)` · `FastMCP` · `Streamlit` · `Plotly`

---

## Scope: What This Is (and Is Not)

This repository is a self-contained, local ML engineering prototype demonstrating a lightweight classical-ML routing layer and covariate-shift observatory without requiring external LLM API keys.

- **What actually runs end-to-end:**
  - **8D Prompt Feature Extraction (`app/ml/feature_engineering.py`):** Extracts deterministic length, heuristic token-budget, regex syntax/math density, structural nesting, and caller latency-SLA features.
  - **Three-Stage Classical ML Bundle (`app/ml/router_engine.py`):** Trains and serializes via `joblib` (`artifacts/ml_router_bundle.joblib`):
    1. `XGBClassifier` (`multi:softprob`, 140 trees, `max_depth=5`) for 3-tier complexity routing.
    2. `XGBRegressor` (`reg:squarederror`, 140 trees, `max_depth=5`) for pre-execution latency estimation (`ms`).
    3. `Pipeline([StandardScaler, IsolationForest(n_estimators=120, contamination=0.04)])` for unsupervised outlier flagging.
  - **PSI Covariate-Shift Monitor (`app/ml/drift_monitor.py`):** Computes 10-quantile Population Stability Index (Laplace smoothing `eps=1e-4`) per feature and overall. The FastAPI drift endpoint evaluates logged `SQLite` telemetry automatically once `>= 25` requests are recorded (otherwise falling back to a 300-sample simulated window).
  - **Interfaces & Persistence:** Async `FastAPI` + `SQLAlchemy 2.0` (`aiosqlite`), a `FastMCP` server (3 tools + 1 resource), a `Streamlit` + `Plotly` dashboard, and 5 automated `pytest` tests.
- **Explicit prototype boundaries (what is synthetic or out of scope):**
  - **Synthetic training data:** Models train on 2,500 synthetic samples (`generate_synthetic_telemetry_dataset`) with distinct regime distributions across Tier 1 (40% of normal), Tier 2 (40% of normal), Tier 3 (20% of normal), and 4% synthetic token-stuffing anomalies (labeled Tier 3). High held-out metrics (`accuracy >= 0.85`, `ROC-AUC >= 0.92`, `R² >= 0.75` asserted in tests) reflect synthetic separability rather than real-world benchmark accuracy.
  - **Decision engine, not a live proxy:** The service recommends a target model tier and logs estimated savings; it does **not** forward HTTP traffic to `vLLM`, `OpenAI`, `Anthropic`, or `Gemini`, nor does it enforce hard request blocking or quality-based fallback escalation.
  - **Simplified blended cost accounting:** Cost estimates apply configurable flat blended rates per 1M total tokens (`$0.10` / `$0.60` / `$10.00` in `app/core/config.py`) rather than separate input/output token pricing or prompt-caching discounts.

---

## Architecture

```mermaid
flowchart TB
    subgraph Interfaces["Interfaces"]
        UI["Streamlit + Plotly Dashboard (ui/streamlit_app.py)"]
        REST["FastAPI Async API (/api/v1)"]
        MCP["FastMCP Server (3 Tools + 1 Resource)"]
    end

    subgraph Features["Feature Extraction & Synthetic Generator"]
        Extractor["8D PromptFeatureExtractor\n(app/ml/feature_engineering.py)"]
        SynthGen["2,500-Row Stratified Synthetic Generator\n(3 Normal Regimes + 4% Anomalies)"]
    end

    subgraph MLBundle["Joblib ML Bundle (app/ml/router_engine.py)"]
        XGBClass["XGBClassifier (multi:softprob)\n3-Tier Routing"]
        XGBReg["XGBRegressor (reg:squarederror)\nLatency Estimation (ms)"]
        IsoForest["StandardScaler + IsolationForest\nOutlier Flagging"]
        FinOps["Blended Token Cost Estimator\nvs. Tier 3 Baseline"]
    end

    subgraph Monitoring["PSI Drift & Async Storage"]
        PSIMonitor["DataDriftMonitor (10-Quantile PSI)\n(app/ml/drift_monitor.py)"]
        AsyncDB[("Async SQLAlchemy 2.0 + SQLite\nRoutingTelemetryLog & MLModelRegistryRecord")]
    end

    UI --> MLBundle
    UI --> PSIMonitor
    REST --> Extractor
    MCP --> MLBundle
    MCP --> PSIMonitor
    SynthGen --> MLBundle
    Extractor --> XGBClass
    Extractor --> XGBReg
    Extractor --> IsoForest
    XGBClass --> FinOps
    XGBReg --> FinOps
    FinOps --> AsyncDB
    AsyncDB --> PSIMonitor
```

---

## Model Design & Drift Formulas

### 1. 8-Dimensional Feature Vector (`app/ml/feature_engineering.py`)
1. `char_length` — raw prompt character count.
2. `word_count` — whitespace-delimited word count.
3. `estimated_input_tokens` — heuristic token count (`1.35 * words + 0.05 * chars`).
4. `expected_output_tokens` — caller-specified completion budget (`16–8192`).
5. `code_syntax_density` — regex match density for code/SQL/CLI syntax constructs.
6. `math_logic_keyword_density` — regex match density for algorithmic/formal-reasoning terms.
7. `structural_nesting_score` — normalized score from line breaks, markdown fences, and brackets.
8. `latency_sla_ms` — caller-specified p95 latency target (`100–30000 ms`).

### 2. Configurable Routing Tiers & Blended Cost Model (`app/core/config.py`)

| Tier Enum | Representative Label in Code | Configured Blended Rate (USD / 1M Tokens) |
| :--- | :--- | :---: |
| `TIER_1_LOCAL_SMALL` | `llama-3.3-8b-instruct (Self-Hosted vLLM)` | `$0.10` |
| `TIER_2_BALANCED_FLASH` | `gemini-2.5-flash / gpt-4o-mini` | `$0.60` |
| `TIER_3_FRONTIER_REASONING` | `claude-3.7-sonnet / gpt-4o` | `$10.00` |

Estimated savings per request compare the selected tier's blended cost against the Tier 3 baseline for `total_tokens = estimated_input_tokens + expected_output_tokens`. Both `sla_compliant` (`predicted_latency_ms <= latency_sla_ms`) and `is_anomaly` (`IsolationForest == -1`) are returned as diagnostic flags alongside routing probabilities.

### 3. Population Stability Index (`app/ml/drift_monitor.py`)
For each feature, the 600-row baseline sample stored inside the `joblib` bundle is partitioned into 10 quantile bins (`eps = 1e-4` clipping):

$$\text{PSI} = \sum_{i=1}^{B} \left(P_i - Q_i\right) \ln\left(\frac{P_i}{Q_i}\right)$$

- `PSI < 0.10` → `HEALTHY`
- `0.10 <= PSI < 0.25` → `MODERATE_DRIFT`
- `PSI >= 0.25` → `CRITICAL_DRIFT` (`retraining_recommended = True` if aggregate or any single feature breaches `0.25`).

---

## Repository Structure

```text
ml-llm-router/
├── app/
│   ├── api/v1/endpoints.py          # REST routes (/router/predict, /models/metrics, /models/retrain, /observability/drift, /finops/analytics)
│   ├── core/                        # Pydantic v2 settings (pricing, PSI thresholds, seed) & logging
│   ├── db/session.py                # Async SQLAlchemy 2.0 engine & SQLite session dependency
│   ├── mcp/mlops_server.py          # FastMCP server (3 tools, 1 resource)
│   ├── ml/
│   │   ├── drift_monitor.py         # 10-quantile PSI drift calculation & covariate-shift simulator
│   │   ├── feature_engineering.py   # 8D prompt feature extractor & 2,500-row synthetic telemetry generator
│   │   └── router_engine.py         # XGBClassifier, XGBRegressor, IsolationForest & joblib artifact lifecycle
│   ├── models/telemetry.py          # ORM models (RoutingTelemetryLog, MLModelRegistryRecord) & enums
│   ├── schemas/routing.py           # Pydantic v2 request/response contracts
│   └── main.py                      # FastAPI entrypoint with cold-start model warmup & /health
├── ui/streamlit_app.py              # Interactive Streamlit + Plotly routing, feature importance & PSI dashboard
├── tests/test_ml_gateway.py         # 5 automated pytest tests (unit, PSI drift, FastMCP & async API E2E)
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quickstart (Fully Offline)

### Prerequisites
- Python `3.11+` and `uv` (or standard `venv` + `pip`)

### 1. Clone, Install & Run Verification Tests

```bash
git clone [https://github.com/ErfanSaraee/ml-llm-router.git](https://github.com/ErfanSaraee/ml-llm-router.git)
cd ml-llm-router
cp .env.example .env

uv venv --python 3.11
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

uv pip install -r requirements.txt

# Run the 5 automated tests (trains cold-start bundle locally, no API keys required):
uv run pytest -v
```

### 2. Run the FastAPI Server (`port 8000`)

```bash
uv run uvicorn app.main:app --reload --port 8000
```

- **OpenAPI Swagger UI:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

### 3. Run the Streamlit Dashboard (`port 8501`)

```bash
uv run streamlit run ui/streamlit_app.py
```

- **Streamlit UI:** `http://localhost:8501`

### 4. Run with Docker Compose

```bash
docker compose up --build -d
```

---

## API & FastMCP Reference

| Interface | Method / Decorator | Route / Name | Function |
| :--- | :--- | :--- | :--- |
| **REST** | `GET` | `/health` | Service status and active `joblib` model version/metrics |
| **REST** | `POST` | `/api/v1/router/predict` | Extract 8D features, run XGBoost + IsolationForest, log to SQLite |
| **REST** | `GET` | `/api/v1/models/metrics` | Return active classifier/regressor metrics and feature importances |
| **REST** | `POST` | `/api/v1/models/retrain` | Retrain bundle (`n_samples`: `500–20000`), overwrite `joblib`, log registry entry |
| **REST** | `GET` | `/api/v1/observability/drift` | Compute PSI across logged DB rows (`>= 25`) or simulated window (`simulate_severe_drift`) |
| **REST** | `GET` | `/api/v1/finops/analytics` | Aggregate logged routing distribution, anomalies, and estimated USD savings |
| **FastMCP** | `@mcp_server.tool()` | `predict_optimal_llm_tier` | Expose ML routing prediction and cost estimate over MCP |
| **FastMCP** | `@mcp_server.tool()` | `evaluate_population_stability_drift` | Expose PSI drift evaluation over MCP |
| **FastMCP** | `@mcp_server.tool()` | `inspect_active_ml_model_metrics` | Expose active model metrics and feature importances over MCP |
| **FastMCP** | `@mcp_server.resource()` | `mlops://finops/pricing-and-thresholds` | Expose configured tier rates, PSI thresholds, and anomaly contamination rate |

---

## Known Limitations & Path to Production

- **Training labels & quality feedback:** Production routing (e.g., frameworks like RouteLLM or LiteLLM auto-routing) requires training on real preference/eval datasets that pair prompts with actual per-tier answer quality, not synthetic length/keyword heuristics — short prompts can still demand frontier reasoning.
- **Cost accounting fidelity:** Real 2026 LLM FinOps requires separate input vs. output token rates (output tokens typically cost 3–5× input tokens), provider prompt-caching discounts, and batch API pricing rather than a single blended per-token rate.
- **Live proxy, escalation & observability:** Wiring the router into a live inference proxy with quality-triggered fallback escalation, hard abuse rate-limiting, and real latency/cost telemetry capture is outside the scope of this offline prototype.

---

## Author

**Erfan Saraee** — AI Engineer · B.Sc. Computer Science @ Iran University of Science and Technology (IUST)  
[LinkedIn](https://www.linkedin.com/in/erfan-saraee) · [GitHub](https://github.com/ErfanSaraee) · [erfansaraee4102@gmail.com](mailto:erfansaraee4102@gmail.com)
