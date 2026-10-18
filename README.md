# 🧠 Predictive ML-Driven LLM Router, Token FinOps & Drift Observatory

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier_&_Regressor-EB5B00?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-IsolationForest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![FastMCP](https://img.shields.io/badge/FastMCP-MLOps_Server-000000?style=for-the-badge)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy_2.0-Async-D71F00?style=for-the-badge&logo=sqlalchemy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FinOps_&_Drift_UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

An end-to-end **Production MLOps & LLM FinOps Gateway** that eliminates unnecessary frontier LLM token expenditure and latency bottlenecks. Instead of routing every user query to expensive frontier models, this gateway extracts an **8-dimensional syntactic/structural feature vector in `<1ms`** and executes a three-stage classical Machine Learning pipeline (**`XGBoostClassifier`**, **`XGBoostRegressor`**, and **`Scikit-Learn IsolationForest`**) in **`<3ms`** to dynamically route prompts, enforce latency SLAs, block token-stuffing anomalies, and monitor production covariate shift via **Population Stability Index (PSI)**.

---

## 🏗️ End-to-End MLOps & FinOps Architecture

```mermaid
flowchart TB
    subgraph Interfaces["Operator, API & Autonomous Agent Interfaces"]
        UI["Streamlit FinOps & Drift Observatory (Plotly)"]
        REST["FastAPI Async REST Gateway (/api/v1)"]
        MCPClient["External AI Agents (FastMCP Protocol)"]
    end

    subgraph FeatureLayer["Sub-Millisecond Feature Engineering (<1ms)"]
        Extractor["8D Prompt Feature Extractor\n(Token Budget, Code/Math Regex Density, Structural Nesting, SLA)"]
        SynthGen["Stratified Pandas/NumPy Telemetry Generator\n(2,500 Samples across 3 Tiers + 4% Anomaly Regime)"]
    end

    subgraph MLPipeline["Predictive ML Inference & Training Engine (Joblib Artifacts)"]
        XGBClass["XGBoost Classifier (multi:softprob)\nMulti-Class Tier Routing (T1 / T2 / T3)"]
        XGBReg["XGBoost Regressor (reg:squarederror)\nPre-Execution p95 Latency Prediction (ms)"]
        IsoForest["Scikit-Learn Pipeline\nStandardScaler + IsolationForest Anomaly Detector"]
        FinOps["FinOps Token Cost Accounting Engine\nReal-Time USD Savings vs. Frontier Baseline"]
    end

    subgraph Governance["MLOps Drift Observability & Async Persistence"]
        PSIMonitor["Population Stability Index (PSI) Engine\n10-Quantile Covariate Shift & Retraining Alerts"]
        AsyncDB[("SQLAlchemy 2.0 Async Database\nRoutingTelemetryLog & MLModelRegistryRecord")]
    end

    UI --> REST
    MCPClient --> MLPipeline
    MCPClient --> PSIMonitor
    REST --> Extractor
    SynthGen --> XGBClass
    SynthGen --> XGBReg
    SynthGen --> IsoForest
    Extractor --> XGBClass
    Extractor --> XGBReg
    Extractor --> IsoForest
    XGBClass --> FinOps
    XGBReg --> FinOps
    FinOps --> AsyncDB
    AsyncDB --> PSIMonitor
```

---

## 🔬 Mathematical Foundations & ML Pipeline Design

### 1. Sub-Millisecond 8D Feature Engineering (`app/ml/feature_engineering.py`)
To avoid the latency overhead of heavy transformer embeddings on the critical routing path, each incoming prompt $x$ is mapped deterministically in `<1ms` to an 8-dimensional feature vector $\mathbf{f}(x) \in \mathbb{R}^8$:
1. `char_length`: Raw character count.
2. `word_count`: Whitespace-delimited token count.
3. `estimated_input_tokens`: Heuristic token estimation ($\approx 1.35 \times \text{words} + 0.05 \times \text{chars}$).
4. `expected_output_tokens`: Requested completion token budget.
5. `code_syntax_density`: Normalized regex density of programming constructs (`async`, `def`, `SELECT`, `kubectl`, brackets, code fences).
6. `math_logic_keyword_density`: Normalized density of algorithmic and formal reasoning terms (`complexity`, `theorem`, `eigenvalue`, `O(n)`, `deadlock`).
7. `structural_nesting_score`: Composite score of line breaks, markdown code blocks, and nested delimiters.
8. `latency_sla_ms`: Caller-specified maximum acceptable `p95` latency SLA in milliseconds.

### 2. Multi-Model Routing, Latency Regression & FinOps Accounting (`app/ml/router_engine.py`)
| LLM Routing Tier | Representative Target Models | Cost / 1M Tokens | Primary Workload Profile | FinOps Savings vs. Tier 3 |
| :--- | :--- | :---: | :--- | :---: |
| **`TIER_1_LOCAL_SMALL`** | `Llama-3.3-8B-Instruct` (vLLM) | **$0.10** | Greetings, simple FAQs, short translations, classification | **99.0%** |
| **`TIER_2_BALANCED_FLASH`** | `Gemini-2.5-Flash` / `GPT-4o-mini` | **$0.60** | Business summarization, standard RAG synthesis, drafting | **94.0%** |
| **`TIER_3_FRONTIER_REASONING`** | `Claude-3.7-Sonnet` / `GPT-4o` | **$10.00** | Complex distributed systems code, formal math proofs, deep debugging | Baseline (0%) |

For a request with total token volume $T = T_{\text{in}} + T_{\text{out}}$ routed to tier $k \in \{1, 2, 3\}$ with rate $C_k$ (USD per $10^6$ tokens), the **FinOps Cost Savings** $\Delta_{\text{USD}}$ is computed as:

$$\Delta_{\text{USD}} = \max\left(0, \frac{T}{10^6} \times \left(C_{\text{Tier 3}} - C_k\right)\right)$$

### 3. Covariate Shift Detection via Population Stability Index (`app/ml/drift_monitor.py`)
To detect production **Data Drift** across each feature $j \in \{1, \dots, 8\}$, the baseline training distribution $P$ is partitioned into $B = 10$ empirical decile buckets and compared against the live production window $Q$ (with Laplace smoothing $\epsilon = 10^{-4}$):

$$\text{PSI}_j = \sum_{i=1}^{B} \left(P_{j,i} - Q_{j,i}\right) \times \ln\left(\frac{P_{j,i}}{Q_{j,i}}\right)$$

* $\text{PSI} < 0.10 \implies$ **`HEALTHY`** (No significant distribution shift).
* $0.10 \le \text{PSI} < 0.25 \implies$ **`MODERATE_DRIFT`** (Warning threshold).
* $\text{PSI} \ge 0.25 \implies$ **`CRITICAL_DRIFT`** (Automated `XGBoost` retraining recommended).

---

## 📂 Repository Structure

```text
predictive-ml-llm-gateway/
├── app/
│   ├── api/v1/
│   │   └── endpoints.py            # FastAPI routes (/router/predict, /models/retrain, /observability/drift, /finops/analytics)
│   ├── core/
│   │   ├── config.py               # Pydantic v2 Settings, FinOps pricing & PSI drift thresholds
│   │   └── logging.py              # Standardized structured logging
│   ├── db/
│   │   └── session.py              # SQLAlchemy 2.0 AsyncEngine & transactional session dependency
│   ├── mcp/
│   │   └── mlops_server.py         # FastMCP server exposing ML router, metrics & PSI drift tools
│   ├── ml/
│   │   ├── drift_monitor.py        # Population Stability Index (PSI) drift engine & shift simulator
│   │   ├── feature_engineering.py  # <1ms 8D feature extractor & 2,500-row Pandas dataset generator
│   │   └── router_engine.py        # XGBoost Classifier/Regressor, IsolationForest & Joblib persistence
│   ├── models/
│   │   └── telemetry.py            # Async ORM models (RoutingTelemetryLog & MLModelRegistryRecord)
│   ├── schemas/
│   │   └── routing.py              # Strict Pydantic v2 request/response schemas
│   └── main.py                     # FastAPI entrypoint with automatic cold-start model warmup
├── ui/
│   └── streamlit_app.py            # Interactive Streamlit & Plotly FinOps, Feature Importance & PSI Drift UI
├── tests/
│   └── test_ml_gateway.py          # Automated Pytest suite covering ML metrics, PSI drift, FastMCP & APIs
├── .env.example
├── docker-compose.yml              # Multi-container orchestration (FastAPI + Streamlit Observatory)
├── Dockerfile                      # Production Python 3.11 container with libgomp1 OpenMP support
├── pyproject.toml                  # Modern PEP-621 packaging, Ruff & Pytest configuration
└── requirements.txt
```

---

## ⚡ Quickstart

### Option 1: Local Execution with `uv` (Fastest)

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/ErfanSaraee/predictive-ml-llm-gateway.git](https://github.com/ErfanSaraee/predictive-ml-llm-gateway.git)
   cd predictive-ml-llm-gateway
   uv venv --python 3.11
   # On Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```

2. **Run the automated `pytest` suite (verifies feature extraction, XGBoost ROC-AUC > 0.98, IsolationForest, PSI Drift & FastAPI):**
   ```bash
   uv run pytest -v
   ```

3. **Launch the Interactive Streamlit FinOps & Drift Observatory:**
   ```bash
   uv run streamlit run ui/streamlit_app.py
   ```
   *Open `http://localhost:8501` in your browser.*

4. **Launch the FastAPI MLOps Gateway:**
   ```bash
   uv run uvicorn app.main:app --reload --port 8000
   ```
   * Interactive Swagger UI: `http://localhost:8000/docs`

---

### Option 2: Docker Compose (API + FinOps Observatory)

```bash
docker compose up --build -d
```
- **FastAPI MLOps Gateway:** `http://localhost:8000/docs`
- **Streamlit FinOps & Drift Observatory:** `http://localhost:8501`

---

## 📡 REST API & FastMCP Reference

| Interface | Method / Decorator | Endpoint / Tool Name | Description |
| :--- | :--- | :--- | :--- |
| **REST API** | `POST` | `/api/v1/router/predict` | Extract 8D features, run **XGBoost** tier/latency prediction, **IsolationForest** audit & persist FinOps telemetry |
| **REST API** | `GET` | `/api/v1/models/metrics` | Retrieve active model `ROC-AUC`, `Macro-F1`, `MAE`, `R²`, and **XGBoost Feature Importances** |
| **REST API** | `POST` | `/api/v1/models/retrain` | Trigger end-to-end MLOps retraining pipeline, serialize via `Joblib`, and log version to registry |
| **REST API** | `GET` | `/api/v1/observability/drift` | Compute feature-level and aggregate **Population Stability Index (PSI)** data drift report |
| **REST API** | `GET` | `/api/v1/finops/analytics` | Retrieve aggregated USD cost savings, tier routing distribution, and anomaly telemetry |
| **FastMCP** | `@mcp.tool()` | `predict_optimal_llm_tier` | Expose sub-3ms ML tier routing & FinOps cost prediction to external MCP agents |
| **FastMCP** | `@mcp.tool()` | `evaluate_population_stability_drift` | Allow autonomous MLOps agents to query live PSI covariate shift status |
| **FastMCP** | `@mcp.resource()` | `mlops://finops/pricing-and-thresholds` | Expose tier pricing and PSI governance thresholds via standardized MCP URI |

---

## 👨‍💻 Author

**Erfan Saraee**  
Computer Science Student @ **Iran University of Science and Technology (IUST)**  
AI Backend Engineer | Agentic AI, LLM Systems & MLOps  

- **LinkedIn:** [linkedin.com/in/erfan-saraee](https://www.linkedin.com/in/erfan-saraee)
- **GitHub:** [github.com/ErfanSaraee](https://github.com/ErfanSaraee)
- **Email:** [erfansaraee4102@gmail.com](mailto:erfansaraee4102@gmail.com)