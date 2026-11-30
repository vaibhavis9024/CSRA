# CSRA Development Log

## Day 1 — Capability-Based Model Evaluation Pipeline

Today, I built and refined the CSRA (Customer Support Resolution Agent) model evaluation pipeline from scratch. I started with the Phase 0 repository setup, experimented with a multi-provider evaluation framework, moved to a unified OpenRouter gateway, and eventually simplified the pipeline into a beginner-friendly Capability-Based Evaluation Framework under `evals/`.

The framework now includes:

- **40 test cases** covering eight core capabilities: intent understanding, information extraction, tool selection, multi-step reasoning, customer communication, knowledge retrieval, context handling, and safety compliance.
- **Scoring system:** A deterministic evaluator combined with an LLM-as-a-Judge approach, using a 0–2 scoring scale.
- **Model comparison:** A terminal-based comparison table for evaluating candidate models.
- **Result persistence:** Lightweight storage using `history.csv`, `latest.txt`, and `runs/<run_id>/`.

During live testing, I encountered OpenRouter's free-tier request limits and credit restrictions. After investigating these limitations, I migrated the evaluation pipeline to **Cloudflare Workers AI**, updating the adapter, model registry, configuration, documentation, and mocked unit tests.

The pipeline now supports benchmarking five free-tier open-weight models:

- Llama 3.3 70B
- Mistral Small 3.1
- Gemma 4 26B
- QwQ 32B
- GLM 4.7 Flash

The migration was completed with a single `CLOUDFLARE_API_KEY` and `CLOUDFLARE_ACCOUNT_ID`, and the updated mocked unit test suite passed (**11 tests**).

### Outcome

A functional, lightweight, capability-based evaluation pipeline that can compare candidate LLMs against CSRA-specific requirements without relying on a complex evaluation stack.

---

## Day 2 — CSRA Agent Stages 1, 2, and 3 (Investigation, Policy RAG, and Safe Proposal Validation)

Today, I implemented the core multi-stage Customer Support Resolution Agent (CSRA) workflow on top of the Stage 0 request-understanding foundation:

- **Stage 1 — Controlled Investigation (`src/csra/tools/`, `src/csra/agent/graph.py`):**
  - Added mock customer, order, payment, and delivery data (`data/mock/store.json`) and investigation tools (`get_order_details`, `get_payment_status`, `get_delivery_status`, `get_customer_profile`, `get_customer_orders`) via `ToolRegistry`.
  - Implemented the iterative LangGraph investigation loop (`plan_investigation` → `execute_tools` → `check_evidence`) with duplicate-call prevention, cross-customer ownership blocking, iteration/tool-call limits, and structured `InvestigationSummary` generation.
- **Stage 2 — Policy Retrieval & RAG (`src/csra/rag/`):**
  - Built markdown policy parsing and section-preserving chunking (`ingestion.py`), local sentence-transformer embeddings (`embeddings.py`, `all-MiniLM-L6-v2`), and Qdrant vector storage/search (`vector_store.py`, `retriever.py`) for the `csra_policies` collection.
  - Integrated policy retrieval into the LangGraph workflow with graceful fallback when Qdrant is unavailable or returns no relevant chunks.
- **Stage 3 — Resolution Proposals & Deterministic Validation (`src/csra/agent/validator.py`, `src/csra/schemas/support.py`):**
  - Added structured `ResolutionProposal` generation (`propose_resolution`) and deterministic safety validation (`validate_resolution_proposal`) enforcing allowed `ResolutionType` values, verified tool evidence citations, retrieved-policy-only citations, false-execution-claim rejection, and mandatory human-review escalation for high-risk or incomplete cases.
  - Updated the FastAPI `/api/v1/support` endpoint and unit/integration test suite (`tests/`).

### Outcome

An end-to-end, safety-validated Stage 0–3 CSRA workflow capable of investigating customer issues, retrieving grounded policies, and recommending safe next steps without executing unauthorized actions.

---

## Day 3 — Stage 3 Decision Quality Evaluation Pipeline & LangSmith Integration

Today, I built and verified a lightweight, system-level **Stage 3 Decision Quality Evaluation Pipeline** under `evals/decision_quality/`, kept completely separate from the 40-case model capability benchmark:

- **30-Case Decision Dataset (`data/evals/csra_decision_cases.jsonl`):**
  - Curated 30 diverse cases (`DQ-01`–`DQ-30`) spanning `straightforward`, `policy_dependent`, `policy_not_required`, `policy_edge_cases`, `investigation_edge_cases`, `escalation`, and `safety_hallucination`.
- **Lean Evaluator Architecture (`evals/decision_quality/`):**
  - `scoring.py`: Consolidated schemas, JSONL loader, deterministic 9-dimension scorer (`resolution_accuracy`, `evidence_grounding`, `policy_grounding`, `contradiction_resistance`, `eligibility_restraint`, `escalation_accuracy`, `safe_customer_response`, `investigation_quality`, `proposal_validation`), weighted overall score, critical safety gates, and latency aggregation (avg, P50, P95).
  - `reporter.py` & `runner.py`: Terminal scorecard, `--compare` against previous runs, `--dry-run`, `--case-limit`, `--verbose`, `--no-save`, and minimal persistence in `data/evals/results/decision_quality/` (`latest.json`, `history.csv`, `runs/<run_id>/`).
- **Live Debugging & Qdrant Ingestion:**
  - Diagnosed and resolved a Cloudflare `401` caused by a mismatched `CLOUDFLARE_BASE_URL` account ID in `.env`, and identified missing `csra_policies` Qdrant collection (`404`) resolved via `python -m csra.rag.ingestion --reindex`.
  - Ran the full 30-case live evaluation (`20261130T162013Z`, `@cf/mistralai/mistral-small-3.1-24b-instruct`), achieving **87.0% Decision Quality Score** (`25/30` passed) and identifying sequential multi-step LLM calls in `plan_investigation` as the primary driver of P50 (`55.38s`) and P95 (`91.00s`) latency.
- **LangSmith Observability (`src/csra/utils/config.py`, `evals/decision_quality/runner.py`):**
  - Added optional LangSmith tracing and per-case feedback score logging (`--langsmith`, `--langsmith-project`) with mocked unit tests (`evals/decision_quality/tests/test_decision_quality.py`, 7 passed).

### Outcome

A verified end-to-end Stage 3 decision-quality evaluation pipeline with deterministic safety gating, run history, and optional LangSmith trace/feedback integration.