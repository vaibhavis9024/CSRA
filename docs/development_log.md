# CSRA Development Log

## Day 1 — Model Evaluation Pipeline

Today, I built the CSRA model evaluation pipeline from scratch under `evals/`.

I started with a multi-provider setup and experimented with OpenRouter. However, due to free-tier request limits and credit restrictions, I eventually migrated to Cloudflare Workers AI.

The evaluation pipeline now includes:

- 40 test cases covering 8 core capabilities of a customer support agent.
- A 0–2 scoring system combining deterministic evaluation and LLM-as-a-Judge.
- A terminal-based table for comparing different models.
- Result storage using `history.csv`, `latest.txt`, and individual run folders.

I benchmarked five open-weight models:

- Llama 3.3 70B
- Mistral Small 3.1
- Gemma 4 26B
- QwQ 32B
- GLM 4.7 Flash

I also updated the model adapter, configuration, documentation, and unit tests during the migration.

**Verification:** All 11 mocked unit tests passed.

### Outcome

Built a working evaluation pipeline to compare different LLMs based on CSRA's requirements.

---

## Day 2 — Implementing CSRA Stages 1, 2, and 3

Today, I implemented the main investigation, policy retrieval, and resolution workflow for CSRA.

- **Stage 1 — Investigation:** Added mock customer, order, payment, and delivery data along with tools to investigate customer issues. Implemented an iterative LangGraph workflow with ownership checks, duplicate-call prevention, and tool-call limits.

- **Stage 2 — Policy RAG:** Built a policy retrieval pipeline using Markdown documents, Sentence Transformers (`all-MiniLM-L6-v2`), and Qdrant. Integrated policy retrieval into the main workflow with fallback handling when relevant policies are unavailable.

- **Stage 3 — Resolution & Validation:** Added structured resolution proposals and deterministic validation to check tool evidence, policy references, allowed resolution types, and safety rules. High-risk or incomplete cases are routed for human review.

Also updated the FastAPI support endpoint and added unit and integration tests.

### Outcome

Completed the main Stage 0–3 workflow. CSRA can now investigate customer issues, retrieve relevant policies, and suggest safe resolutions without executing unauthorized actions.

---

## Day 3 — Decision Quality Evaluation & LangSmith Integration

Today, I built a separate evaluation pipeline to test how well the complete CSRA system makes decisions. This is different from the 40-case model benchmark.

The new pipeline includes:

- **30 test cases:** Created `DQ-01` to `DQ-30` covering normal requests, policy-dependent cases, investigation issues, escalations, and safety-related scenarios.
- **9 evaluation dimensions:** Added scoring for resolution accuracy, evidence grounding, policy grounding, contradiction resistance, eligibility restraint, escalation accuracy, customer safety, investigation quality, and proposal validation.
- **Performance tracking:** Added average, P50, and P95 latency measurements.
- **Result storage:** Added `latest.json`, `history.csv`, and individual run folders.
- **Comparison options:** Added support for comparing runs, dry runs, limiting test cases, and verbose output.

During live testing, I also fixed a Cloudflare authentication issue and recreated the missing Qdrant policy collection.

The first full 30-case evaluation achieved an **87% Decision Quality Score**, with 25 out of 30 cases passing.

I also found that sequential LLM calls during investigation were a major reason for high latency (P50: 55.38s, P95: 91.00s).

Finally, I integrated LangSmith for tracing and logging evaluation feedback.

**Verification:** All 7 new evaluation-related unit tests passed.

### Outcome

Built a separate system-level evaluation pipeline to measure CSRA's decision quality, safety, and performance, with optional LangSmith integration.

---

## Day 4 — Decision Quality Fixes (Phase 1)

Today, I focused on fixing the issues identified by the previous decision quality evaluation runs.

I investigated several failing cases and implemented the following improvements:

- **Risk-based escalation:** Added deterministic checks for security issues, requests for human support, policy exceptions, and prompt injection. These cases now require human review instead of being treated as normal clarification requests.

- **Missing fields handling:** Improved how CSRA identifies missing information. Fixed cases where null backend values or information already available through tools were incorrectly treated as missing customer details.

- **Tool dependencies:** Made payment and delivery status checks dependent on successful order lookup. Also strengthened customer ownership checks to prevent cross-customer data access.

- **Error handling:** Updated the system to treat tool errors as valid evidence when appropriate, rather than ignoring them or interpreting them as successful results.

- **Proposal validation:** Added one repair attempt when a resolution proposal fails validation. If the repaired proposal still fails, the system now generates a safe human escalation fallback instead of returning an empty result.

- **Testing:** Added regression tests for the new fixes and updated the configuration for Cloudflare API tokens and LangSmith.

**Verification:** 75 tests passed, along with successful dry-run checks for both evaluation pipelines.

### Outcome

Improved CSRA's decision-making reliability and safety through better escalation logic, tool dependency checks, validation, and fallback handling.