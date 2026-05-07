---
name: analyzing-trace-failures
description: >
  Runs trace-grounded error analysis on a Databricks AI agent: samples MLflow
  traces, open-codes failures, axial-codes them into a small taxonomy, and
  writes labels to a UC Delta table the next skills consume. Use when the
  surface is known but failure modes are not yet named, after a model or
  prompt change, or before judges or release gates are written. Do NOT use
  when failure modes are already labeled, the surface is unknown, or no
  traces and no synthesis path exist.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - databricks:review-app
  - databricks:inference-tables
  - databricks:unity-catalog
databricks_artifacts:
  - mlflow.search_traces
  - mlflow.entities.Trace
  - <catalog>.<schema>.labeled_traces_v<n>
next_skills:
  - writing-mlflow-judges
  - synthesizing-agent-eval-data
  - curating-traces-into-datasets
  - calibrating-judges-with-human-feedback
---

# Analyzing Trace Failures

Produce a small, application-grounded failure taxonomy from MLflow traces and persist per-trace labels to a governed UC Delta table that downstream judge-writing, dataset-curation, and calibration skills can read.

## Overview

1. Confirm prerequisites: experiment ID, surface known, traces reachable via `mlflow.search_traces`.
2. Sample ~100 traces using the strategy ladder below.
3. Open-code each trace: read inputs, spans, outputs; record one observation per failing trace.
4. After 30-50 traces, axial-code observations into 5-10 candidate failure modes.
5. Label every trace in the sample against the candidate taxonomy; split or merge as labels conflict.
6. Stop when the last 20 traces produce no new failure modes.
7. Write final labels to `<catalog>.<schema>.labeled_traces_v<n>` and hand off to the next skill.

## Prerequisites

- An MLflow experiment with traces: `mlflow.search_traces(experiment_ids=[...])` returns rows.
- The agent surface is identified (RAG, Genie, Supervisor, tool-using, Document Intelligence, custom). If not, run `databricks-eval-audit` first.
- A Unity Catalog catalog and schema you can write to.
- A labeler identity (your username, or SME usernames if Review App is in use).

If no traces exist, do not synthesize a taxonomy from imagination. Route to `synthesizing-agent-eval-data`, run the agent on the synthesized inputs to produce traces, then return here.

## Sampling

Target sample size: **~100 traces**. This is where new traces typically stop revealing new failure modes for a single surface. Increase for multi-surface systems (≥50 traces per surface).

Strategy ladder — combine, do not pick one:

1. **Random** — always include. Surfaces unknown unknowns. Use `mlflow.search_traces(experiment_ids=[...], max_results=N, order_by=["timestamp_ms RANDOM"])` or post-filter with `df.sample(n=...)`.
2. **Outliers** — sort by `execution_time_ms`, total span count, total token usage, or tool-call count. Take top and bottom 5%.
3. **Embedding clustering** — embed the trace's root input with a Databricks Foundation Model embedding endpoint, run `KMeans(k=10)`, sample 1-2 traces per cluster.
4. **Feedback-driven** — Inference Table rows with `databricks_request_id` matching thumbs-down or guardrail-flag events; or Review App assessments with `result = 'Fail'`.
5. **Classifier-driven** — if any scorer already exists, sample where scorers disagree or confidence is low.

Default mix for a fresh analysis: 60 random + 20 outliers + 20 feedback-driven. Drop feedback-driven if production feedback is absent; replace with clustering.

## Open Coding

For each sampled trace, read it end-to-end and record one observation if it failed. Read the spans, not just the final output — the cause is usually upstream.

Read these fields from each `trace.data.spans` entry:

- `span_type` — `LLM`, `RETRIEVER`, `TOOL`, `CHAIN`, `AGENT`, `PARSER`
- `name` — span identifier
- `inputs`, `outputs` — payloads
- `attributes` — tool name, retrieval index, model endpoint, token counts
- `status` — `OK`, `ERROR`, includes exception type and message

Surface-specific reading order:

| Surface | Read first | Then |
|---|---|---|
| RAG / Knowledge Assistant | `RETRIEVER` span output (chunks + scores) | final `LLM` span output, check citations against chunks |
| Genie space | `genie_query` span emitted SQL | NL question vs SQL semantics, executed result |
| Supervisor agent | `supervisor_route` span selection | nested sub-agent traces, return path |
| Tool-using custom agent | tool-call span `inputs` | tool `outputs` and any retry spans |
| Document Intelligence | `parse_document` span output | extracted JSON vs source page |

Recording rules:

- Pass/Fail is binary at the trace level. Multi-failure traces get one Fail and a single observation naming the **first** thing that broke.
- Write what you saw, not why you think it happened. "Retriever returned 0 chunks for `claim_id=A123`" not "The retriever probably has an indexing bug".
- One observation per trace. Resist the urge to enumerate every issue.
- Do not start from a pre-built failure list. Categories must come from the data.

Working table (Pandas or notebook):

```python
import pandas as pd
notes = pd.DataFrame(columns=[
    "trace_id", "verdict", "first_failure_span", "observation", "labeler_id"
])
```

## Axial Coding

After 30-50 open-coded traces, group observations into a candidate taxonomy. Do this before finishing the sample — sharper categories make the rest of the labeling faster and surface gaps to look for.

Procedure:

1. List all observations.
2. Cluster by the **span where the failure originates**, then by the **mechanism** within that span. Same surface span + same mechanism = same category.
3. Split observations that look textually similar but have different root spans (e.g., "missing pet-friendly filter" in retrieval vs in SQL emission are different categories).
4. Merge categories whose fixes would be the same edit.
5. Aim for 5-10 categories. Fewer than 5 means the taxonomy is too coarse to drive judges. More than 10 means at least two will collapse on re-labeling.

Each category needs:

- A short ID: `retrieval_miss`, `citation_unsupported`, `genie_sql_wrong_grouping`, `supervisor_routed_wrong_agent`, `tool_param_missing`, `tool_called_unnecessarily`, `parser_dropped_field`, `abstain_when_answerable`, `latency_outlier`, `cost_blowup`.
- A one-sentence pass/fail definition naming the observable signal in the trace.
- 2-4 example trace IDs from the sample.

Example category card:

```
ID: citation_unsupported
Definition: The final assistant message contains a numeric value, named
entity, or policy clause that does not appear in any chunk returned by the
RETRIEVER span.
Span: final LLM span output, compared against RETRIEVER span output.
Examples: trace_a1b2, trace_c3d4, trace_e5f6
```

Drop any category whose only members are stylistic preferences ("tone is too formal") unless tone is a documented requirement of the surface.

## Labeling

Apply the candidate taxonomy to every trace in the sample, including ones initially marked Pass — re-reading with categories often reverses verdicts.

Labeling options, in order of preference:

1. **Review App** — when SMEs are labeling. Create a labeling session via `mlflow.genai.labeling.create_labeling_session(name=..., assigned_users=[...], label_schemas=[...])`. Assessments are written to the experiment and joinable to traces by `trace_id`.
2. **Notebook + UC table** — when the analyst is labeling. Maintain a Pandas DataFrame and write to UC Delta.
3. **Spreadsheet export** — only if neither of the above is available; re-import to UC immediately.

Each label row must include:

| Column | Type | Notes |
|---|---|---|
| `trace_id` | STRING | from `mlflow.search_traces` |
| `experiment_id` | STRING | parent experiment |
| `surface` | STRING | RAG / Genie / Supervisor / etc. |
| `verdict` | STRING | `pass` or `fail` |
| `failure_mode` | STRING | category ID, NULL if pass |
| `first_failure_span` | STRING | span name where the failure originated |
| `notes` | STRING | one-line free text grounded in the trace |
| `labeler_id` | STRING | Databricks username |
| `labeled_at` | TIMESTAMP | when labeled |
| `taxonomy_version` | INT | bump when categories change |

Persist with:

```python
spark.createDataFrame(notes).write.mode("overwrite").saveAsTable(
    "<catalog>.<schema>.labeled_traces_v1"
)
```

Multi-failure traces: pick the **first failing span** in execution order. If you need to record secondary failures, add a separate `secondary_failure_modes ARRAY<STRING>` column rather than duplicating rows.

## Stopping Criteria

Stop sampling and labeling when **the last 20 traces produced no new failure mode**. If they did, sample 20 more and re-evaluate the taxonomy.

For systems with high diversity, saturation may take 150-200 traces. Do not exceed 250 in a single pass — at that point split by surface or slice and run separate analyses.

## Iterating the Taxonomy

Expect to revise the taxonomy 2-3 times during a single labeling pass. Each revision:

- Bump `taxonomy_version`.
- Re-label all rows under the old version against the new categories — do not leave mixed versions in `labeled_traces_v<n>`.
- Write the new version to a new table suffix (`labeled_traces_v2`) only after the sample size or surface set changes; otherwise overwrite in place.

## Prioritization

After labels are persisted, compute failure rates:

```python
from pyspark.sql import functions as F
df = spark.table("<catalog>.<schema>.labeled_traces_v1")
df.filter(F.col("verdict") == "fail") \
  .groupBy("failure_mode") \
  .agg(F.count("*").alias("n"), F.countDistinct("trace_id").alias("traces")) \
  .orderBy(F.desc("n")) \
  .display()
```

Rank by `count * business_severity`. The top category is the next thing to fix or to write a judge for. Severity is a property of the surface, not of the trace — agree it with the product owner before ranking.

## Mapping Findings to Next Skills

| Finding | Next skill |
|---|---|
| ≥1 failure mode with ≥20 Pass and ≥20 Fail labels and the criterion is judgable | `writing-mlflow-judges` |
| Sample lacks coverage for a surface, slice, or adversarial pattern | `synthesizing-agent-eval-data` |
| The labeled set itself should become a versioned eval dataset | `curating-traces-into-datasets` |
| A judge already exists but its agreement with these labels is unknown | `calibrating-judges-with-human-feedback` |

Cap routing at the highest-impact failure mode plus its dataset/judge follow-ons. Do not route to more than two next skills per analysis.

## Use when

- The agent surface is known but failure modes have never been catalogued from real traces.
- The model, prompt, or tools changed and the prior taxonomy may be stale.
- Production monitoring fired a regression and you need to localize the cause class.
- A release is imminent and judges or release gates are about to be written without a grounded taxonomy.

## Do not use when

- Failure modes are already labeled in `<catalog>.<schema>.labeled_traces_v<n>` and the underlying agent has not changed — go directly to `writing-mlflow-judges` or `curating-traces-into-datasets`.
- The surface itself is unknown — run `databricks-eval-audit` first.
- No traces exist and no synthesis path is acceptable — the analysis would invent a taxonomy.
- The user only wants platform mechanics (how to enable tracing, how to write to UC) — defer to `mlflow:tracing` and `databricks:unity-catalog`.

## Composes with

- mlflow:tracing — `mlflow.search_traces`, `trace.data.spans`, span schema
- mlflow:genai-evaluate — downstream consumption of labeled traces in `mlflow.genai.evaluate`
- databricks:review-app — SME labeling surface
- databricks:inference-tables — production trace source for feedback-driven sampling
- databricks:unity-catalog — governed storage for `labeled_traces_v<n>`

## Output

Return:

1. The detected surface and the experiment ID analyzed.
2. The sampling strategy mix used and the final sample size.
3. The taxonomy: 5-10 category cards (ID, definition, span, example trace IDs).
4. The fully-qualified UC table name where labels were written and its row count.
5. Failure rates by category, sorted descending.
6. The single recommended next skill and the rationale, plus at most one secondary skill.

## Anti-Patterns

- Brainstorming a failure list before reading any traces.
- Reusing a generic taxonomy (`hallucination`, `toxicity`, `coherence`) instead of deriving from spans.
- Inferring root cause from the final assistant message without inspecting upstream spans.
- Recording multi-paragraph narratives instead of one observation grounded in a span.
- Labeling every trace as Fail in multiple categories — pick the first failing span.
- Skipping random sampling because outlier or feedback samples felt richer.
- Storing labels in a CSV in DBFS or a notebook-local DataFrame instead of a UC Delta table.
- Writing judges or release gates before labels are persisted and the taxonomy is stable.
- Treating one analysis pass as permanent; re-run after model swap, prompt rewrite, or tool change.
- Routing to more than two next skills from a single analysis.

## Example prompts

- "We have 5,000 MLflow traces from our Knowledge Assistant — categorize the failures."
- "Run error analysis on this experiment before we write any judges."
- "Production thumbs-down rate jumped after the prompt rewrite; sample and label."
- "Which failure modes dominate our Supervisor agent traces from last week?"
- "Build the labeled_traces table the calibration skill needs."
