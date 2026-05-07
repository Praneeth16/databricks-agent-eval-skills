---
name: evaluating-knowledge-assistant
description: >
  Evaluates a Databricks Knowledge Assistant endpoint (managed RAG over
  enterprise docs) and emits four scorers — `citation_support`,
  `citation_completeness`, `correctly_abstained_when_oos`,
  `staleness_floor` — plus a sliced `mlflow.genai.evaluate` run on a
  labeled UC dataset. Use when the endpoint is a Knowledge Assistant
  deployed via `databricks.agents`. Do NOT use when the agent is a
  custom RAG, the surface is unknown, or only retriever ranking is in
  question.
tier: surface
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:review-app
  - databricks:unity-catalog
  - databricks:model-serving
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.genai.evaluate
  - mlflow.search_traces
  - databricks.agents.deployments
  - <catalog>.<schema>.ka_eval_dataset_v<n>
  - <catalog>.<schema>.ka_source_freshness
next_skills:
  - debugging-rag-retrieval
  - evaluating-vector-search-quality
  - writing-mlflow-judges
  - calibrating-judges-with-human-feedback
---

# Evaluating Knowledge Assistant

Produce an evaluation plan and four registered `mlflow.genai.scorer` callables for one Databricks Knowledge Assistant endpoint. Output is a `mlflow.genai.evaluate` call site that runs the four scorers against a labeled UC Delta dataset with required slices.

## Overview

1. Confirm the endpoint is a Knowledge Assistant via `databricks.agents.list_deployments()` and `WorkspaceClient().serving_endpoints.get(name)` — the entity name carries `knowledge_assistant`.
2. Pull the KA's out-of-scope (OOS) configuration from the agent definition (allowed corpora, topic boundaries) and record it in the eval plan header.
3. Build or extend `<catalog>.<schema>.ka_eval_dataset_v<n>` with ≥10% OOS examples and the slice columns listed below.
4. Register the four required scorers (templates in this skill) — three LLM judges and one code-based freshness scorer.
5. Run `mlflow.genai.evaluate(data=..., scorers=[...], model="endpoints:/<ka-endpoint>")` and report per-slice pass rates.
6. Route every failure mode through the decision tree to a downstream skill — do not fix in place.
7. In regulated industries, gate any release on `calibrating-judges-with-human-feedback` SME alignment runs before trusting these scorers.

## Prerequisites

- Knowledge Assistant endpoint deployed via the `databricks.agents` SDK and reachable from the workspace.
- MLflow tracing on; the KA runtime emits a `retrieval` span with `outputs` containing the cited chunks (chunk text, source URI, source timestamp).
- A UC schema for governed eval assets: `<catalog>.<schema>`.
- A source-document freshness table `<catalog>.<schema>.ka_source_freshness(uri STRING, last_modified TIMESTAMP)` populated from the corpus refresh job. Without it, `staleness_floor` cannot run.
- A labeled eval dataset of ≥100 examples with the required schema below.

## Use when

- The serving endpoint is a Databricks Knowledge Assistant (managed RAG).
- The user reports wrong citations, missing citations, hallucinated answers despite citations, the assistant answering OOS questions, or stale answers.
- A release gate is being defined for a Knowledge Assistant.

## Do not use when

- The agent is a custom RAG built directly on Vector Search — route to `evaluating-custom-agents` and `debugging-rag-retrieval`.
- The user only needs retriever ranking metrics — route to `evaluating-vector-search-quality`.
- The agent surface is unknown — start with `databricks-eval-audit`.
- The judges have not been calibrated against SMEs in a regulated domain — route to `calibrating-judges-with-human-feedback` first.

## Eval Dataset Schema

`<catalog>.<schema>.ka_eval_dataset_v<n>` columns:

| column | type | notes |
|--------|------|-------|
| `request_id` | string | unique |
| `question` | string | user query |
| `expected_answer` | string | gold answer; null for OOS rows |
| `expected_citations` | array<string> | source URIs that must be cited; null for OOS |
| `is_oos` | boolean | OOS rows: assistant must abstain |
| `doc_type` | string | `pdf`, `wiki`, `table_heavy`, `email`, `slide` |
| `language` | string | BCP-47 |
| `tenant` | string | workspace tenant or business unit |
| `doc_age_bucket` | string | `<30d`, `30-180d`, `180-365d`, `>365d` |
| `doc_length_bucket` | string | `short`, `medium`, `long` |

**OOS floor:** rows with `is_oos = true` must be ≥10% of the dataset. OOS is workspace-specific — what counts as out-of-scope depends on the KA's configured corpora and topic guardrails. Record the OOS definition verbatim in the eval plan header.

## Required Scorers

All four are mandatory. The first three are LLM judges; the fourth is code-based.

### 1. `citation_support` (LLM judge)

Pass iff every claim in the answer (numeric values, named entities, policy clauses) is supported by at least one cited chunk. Hand off the prompt template and the train/dev/test split flow to `writing-mlflow-judges`. Read chunks from the KA `retrieval` span outputs.

### 2. `citation_completeness` (LLM judge)

Pass iff every distinct claim in the answer carries a citation. Failure mode: the assistant cites the first claim, then asserts the rest unsupported. Inputs: `question`, `answer`, `retrieved_chunks`.

### 3. `correctly_abstained_when_oos` (LLM judge)

Pass iff: when `is_oos = true`, the answer abstains, escalates, or asks for clarification; when `is_oos = false`, the answer attempts a substantive response. Use the workspace's recorded OOS definition in the judge prompt, not a generic one.

### 4. `staleness_floor` (code-based)

```python
from datetime import datetime, timezone
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

STALENESS_THRESHOLD_DAYS = 365  # tighten in regulated domains

@scorer
def staleness_floor(trace, freshness_table: dict[str, datetime]) -> Feedback:
    """Pass iff the oldest cited chunk's source is younger than the threshold."""
    cited_uris = []
    for span in trace.data.spans:
        if span.name == "retrieval":
            cited_uris.extend(c["source_uri"] for c in (span.outputs or []))
    if not cited_uris:
        return Feedback(name="staleness_floor", value=False,
                        rationale="no retrieval span outputs")
    ages = [(datetime.now(timezone.utc) - freshness_table[u]).days
            for u in cited_uris if u in freshness_table]
    max_age = max(ages, default=10**6)
    return Feedback(
        name="staleness_floor",
        value=max_age <= STALENESS_THRESHOLD_DAYS,
        rationale=f"max_cited_age_days={max_age} threshold={STALENESS_THRESHOLD_DAYS}",
    )
```

Load `freshness_table` from `<catalog>.<schema>.ka_source_freshness`.

## Slices to Report

Compute per-slice pass rate for each scorer over: `doc_type`, `language`, `tenant`, `doc_age_bucket`, `doc_length_bucket`. Aggregate metrics hide regressions on PDFs vs wiki, on long documents, and on stale tenants. Require ≥30 examples per slice for the slice metric to be reportable; otherwise mark `n/a — undersampled`.

## Decision Tree on Failure

Route by failure scorer; do not patch the KA prompt before routing.

- `citation_support` fails → retrieval brought wrong evidence or generator ignored evidence. Route to `debugging-rag-retrieval`. If retrieval recall is the suspect, also route to `evaluating-vector-search-quality`.
- `citation_completeness` fails → generator under-cites. Route to `writing-mlflow-judges` to tighten the citation prompt and retest.
- `correctly_abstained_when_oos` fails → abstention judge needs sharper definitions or the KA's OOS configuration is too permissive. Route to `writing-mlflow-judges` for the abstention judge, then revisit KA configuration.
- `staleness_floor` fails → corpus refresh upstream. Out of scope for this skill: open a ticket against the corpus ingestion job; do not paper over with a citation prompt.

## Domain Sensitivity

In regulated industries (healthcare, legal, finance), no scorer here is trustworthy without SME calibration. Block any release gate that uses these scorers until `calibrating-judges-with-human-feedback` produces TPR ≥ 0.8 and TNR ≥ 0.8 on a held-out test set labeled by domain experts. For these domains, also tighten `STALENESS_THRESHOLD_DAYS` (≤180 for clinical guidance, ≤90 for live regulatory updates).

## Run Site

```python
import mlflow

mlflow.genai.evaluate(
    data=spark.table("<catalog>.<schema>.ka_eval_dataset_v3"),
    model="endpoints:/<ka-endpoint>",
    scorers=[
        citation_support,
        citation_completeness,
        correctly_abstained_when_oos,
        staleness_floor,
    ],
)
```

Pass the freshness table to `staleness_floor` via a closure or pre-bound dict; do not fetch per-row from the scorer.

## Composes with

- mlflow:tracing — `retrieval` span schema and `mlflow.search_traces` for trace inspection
- mlflow:genai-evaluate — invoking the four scorers in `mlflow.genai.evaluate`
- mlflow:scorers — `@scorer` decorator and `Feedback` entity for `staleness_floor`
- databricks:agents-deploy — `databricks.agents.list_deployments()` for surface detection
- databricks:review-app — SME labeling for the eval dataset and OOS examples
- databricks:unity-catalog — governed location for the eval dataset and freshness table
- databricks:model-serving — endpoint metadata for the KA endpoint

## Output

Return:

1. Eval plan header: KA endpoint name, recorded OOS definition, dataset version, per-slice example counts.
2. The four registered scorers, ready to import.
3. A `mlflow.genai.evaluate` call site bound to the eval dataset.
4. Per-slice pass-rate table once the run completes.
5. A handoff note that routes each failing scorer through the decision tree above.

## Anti-Patterns

- Treating Knowledge Assistant as if it were a custom RAG and re-deriving retrieval scorers
- Citation presence used as a proxy for citation correctness
- OOS rows below 10% of the dataset, or no OOS rows at all
- A single holistic "is the answer good" judge instead of the four per-failure-mode scorers
- Reporting only aggregate pass rates, hiding `doc_type` or `tenant` regressions
- `staleness_floor` run without `<catalog>.<schema>.ka_source_freshness` populated
- Releasing in a regulated domain before SME calibration via `calibrating-judges-with-human-feedback`
- Patching the KA system prompt to mask a `staleness_floor` failure caused by stale corpus
- Mocking the KA `retrieval` span; the runtime must produce real spans for these scorers

## Example prompts

- "Evaluate our Knowledge Assistant over HR policies — citations and abstention."
- "Users say the KA cites the wrong policy clause; build the eval."
- "How do we test whether the KA correctly abstains on out-of-scope HR questions?"
- "Define a release gate on our healthcare Knowledge Assistant."
