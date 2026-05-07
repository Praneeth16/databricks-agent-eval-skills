---
name: evaluating-latency-cost
description: >
  Turns MLflow span timings and token-usage attributes into governed latency
  and cost metrics, registers `mlflow.genai.scorer` callables for `total_ms`
  and `cost_usd`, and writes the per-trace metrics Delta table release gates
  consume. Use when computing Champion latency p95 and cost-per-1k baselines
  or diagnosing a Candidate or production tail regression. Do NOT use when
  MLflow tracing is off, the FM endpoint price table is absent, or the
  regression is a quality regression.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:inference-tables
  - databricks:unity-catalog
  - databricks:asset-bundles
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - mlflow.genai.evaluate
  - uc-table-fm-endpoint-pricing
  - uc-table-latency-cost-metrics
next_skills:
  - defining-release-gates
  - setting-up-production-monitoring
  - evaluating-supervisor-agent
---

# Evaluating Latency and Cost

Produce per-span and per-trace latency and cost metrics from MLflow traces, register `mlflow.genai.scorer` callables that emit `total_ms` and `cost_usd` `Feedback`, and persist a governed `<catalog>.<schema>.latency_cost_v<n>` Delta table that `defining-release-gates` reads.

## Overview

1. Confirm MLflow tracing is on and `mlflow.search_traces(...)` returns spans with `start_time_ns`, `end_time_ns`, and `attributes`.
2. Load (or create) the Foundation Model price table `<catalog>.<schema>.fm_endpoint_pricing` keyed by `endpoint_name` and `version_effective_at`.
3. Compute per-span latency and per-trace end-to-end latency from span timestamps; bucket spans into `retrieval_ms`, `tool_ms`, `llm_ms` by `span.span_type`.
4. Compute per-span token usage from `mlflow.chat.usage.prompt_tokens` and `completion_tokens` attributes; join to the price table on `model_name` to get `cost_usd`.
5. Register two `@scorer` callables (`latency_total_ms`, `cost_usd`) returning `Feedback`; pass them to `mlflow.genai.evaluate(scorers=[...])` alongside quality scorers.
6. Aggregate the same logic over the Inference Table via SQL Warehouse and write `<catalog>.<schema>.latency_cost_v<n>`.
7. Emit the metric set (p50/p95/p99 latency, cost mean and p95, tail-cost ratio, per-tool overhead, per-slice splits) and the gate-input thresholds for `defining-release-gates`.

## Prerequisites

- MLflow tracing enabled on the agent; traces exist in the experiment.
- Foundation Model endpoint pricing recorded in `<catalog>.<schema>.fm_endpoint_pricing` with columns `endpoint_name`, `model_name`, `price_per_1k_input_usd`, `price_per_1k_output_usd`, `version_effective_at`. New endpoints must be appended with a new `version_effective_at`; never overwrite history.
- `databricks:inference-tables` is enabled on the serving endpoint when computing production aggregates.
- Slice columns from `analyzing-trace-failures` (e.g. `surface`, `route`, `tool_count`, `tenant`).

## Trace Field Selectors

Read these fields from `trace.data.spans[*]`:

| Field | Source |
|---|---|
| span latency ns | `end_time_ns - start_time_ns` |
| trace end-to-end ns | `max(end_time_ns) - min(start_time_ns)` over all spans |
| span bucket | `span.span_type` ∈ {`RETRIEVER`, `TOOL`, `LLM`, `CHAIN`, `AGENT`} |
| prompt tokens | `span.attributes["mlflow.chat.usage.prompt_tokens"]` |
| completion tokens | `span.attributes["mlflow.chat.usage.completion_tokens"]` |
| model name | `span.attributes["mlflow.chat.usage.model_name"]` (fallback `attributes["model_name"]`) |
| tool name | `span.name` when `span_type == "TOOL"` |
| sub-agent route | `span.attributes["supervisor.route"]` for Supervisor surfaces |

If `mlflow.chat.usage.*` is absent on an LLM span, mark `cost_usd = NULL` for that trace and emit `cost_coverage_pct` in the report. Do not silently impute.

## Scorer Templates

Both scorers take `trace` and read spans directly. Register both and pass them to `mlflow.genai.evaluate` alongside quality scorers so a single run produces aligned quality and performance metrics.

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

NS_PER_MS = 1_000_000

@scorer
def latency_total_ms(trace) -> Feedback:
    spans = trace.data.spans
    start = min(s.start_time_ns for s in spans)
    end = max(s.end_time_ns for s in spans)
    total_ms = (end - start) / NS_PER_MS
    by_type = {"RETRIEVER": 0.0, "TOOL": 0.0, "LLM": 0.0}
    for s in spans:
        if s.span_type in by_type:
            by_type[s.span_type] += (s.end_time_ns - s.start_time_ns) / NS_PER_MS
    return Feedback(
        name="latency_total_ms",
        value=total_ms,
        rationale=f"retrieval={by_type['RETRIEVER']:.1f} tool={by_type['TOOL']:.1f} llm={by_type['LLM']:.1f}",
    )
```

```python
@scorer
def cost_usd(trace) -> Feedback:
    from databricks.sdk.runtime import spark
    prices = {
        r["model_name"]: (r["price_per_1k_input_usd"], r["price_per_1k_output_usd"])
        for r in spark.table("main.eval.fm_endpoint_pricing")
            .filter("version_effective_at = (select max(version_effective_at) from main.eval.fm_endpoint_pricing)")
            .collect()
    }
    total = 0.0
    coverage = 0
    seen = 0
    for s in trace.data.spans:
        if s.span_type != "LLM":
            continue
        seen += 1
        attrs = s.attributes or {}
        model = attrs.get("mlflow.chat.usage.model_name") or attrs.get("model_name")
        pin = attrs.get("mlflow.chat.usage.prompt_tokens")
        pout = attrs.get("mlflow.chat.usage.completion_tokens")
        if model in prices and pin is not None and pout is not None:
            ip, op = prices[model]
            total += (pin / 1000.0) * ip + (pout / 1000.0) * op
            coverage += 1
    value = total if seen == 0 or coverage == seen else None
    return Feedback(name="cost_usd", value=value, rationale=f"llm_spans={seen} priced={coverage}")
```

`mlflow.genai.evaluate(data=eval_table, scorers=[latency_total_ms, cost_usd, *quality_scorers], model=...)` writes both as run metrics; release gates read `metrics["latency_total_ms/p95"]` and `metrics["cost_usd/mean"]`.

## Per-Trace Cost Query

The same logic, expressed in SQL over the Inference Table, populates the metrics Delta table and the production monitor. The query joins each LLM span's `model_name` to the price table version that was effective when the trace ran.

```sql
CREATE OR REPLACE TABLE main.eval.latency_cost_v1 AS
WITH spans AS (
  SELECT
    t.databricks_request_id AS trace_id,
    t.timestamp              AS trace_ts,
    t.surface, t.route, t.tool_count,
    explode(t.trace.data.spans) AS s
  FROM main.eval.inference_table_traces t
),
span_metrics AS (
  SELECT
    trace_id, trace_ts, surface, route, tool_count,
    s.span_type,
    (s.end_time_ns - s.start_time_ns) / 1e6 AS span_ms,
    s.attributes['mlflow.chat.usage.model_name']        AS model_name,
    CAST(s.attributes['mlflow.chat.usage.prompt_tokens']     AS BIGINT) AS prompt_tokens,
    CAST(s.attributes['mlflow.chat.usage.completion_tokens'] AS BIGINT) AS completion_tokens
  FROM spans
),
priced AS (
  SELECT
    sm.*,
    p.price_per_1k_input_usd  AS pin,
    p.price_per_1k_output_usd AS pout
  FROM span_metrics sm
  LEFT JOIN main.eval.fm_endpoint_pricing p
    ON p.model_name = sm.model_name
   AND p.version_effective_at = (
        SELECT MAX(version_effective_at) FROM main.eval.fm_endpoint_pricing p2
        WHERE p2.model_name = sm.model_name AND p2.version_effective_at <= sm.trace_ts
   )
)
SELECT
  trace_id,
  any_value(surface)    AS surface,
  any_value(route)      AS route,
  any_value(tool_count) AS tool_count,
  SUM(CASE WHEN span_type = 'RETRIEVER' THEN span_ms END) AS retrieval_ms,
  SUM(CASE WHEN span_type = 'TOOL'      THEN span_ms END) AS tool_ms,
  SUM(CASE WHEN span_type = 'LLM'       THEN span_ms END) AS llm_ms,
  SUM(span_ms)                                            AS total_ms,
  SUM(prompt_tokens)                                      AS prompt_tokens,
  SUM(completion_tokens)                                  AS completion_tokens,
  SUM((prompt_tokens / 1000.0) * pin
    + (completion_tokens / 1000.0) * pout)                AS cost_usd,
  named_struct('surface', any_value(surface), 'route', any_value(route)) AS slice_keys
FROM priced
GROUP BY trace_id;
```

Schedule this as a Databricks Asset Bundle job that refreshes `latency_cost_v<n>` hourly off the Inference Table. Bump `<n>` on schema change; never overwrite an older version.

## Metric Set

Compute and report these from `latency_cost_v<n>`. Slice each by every column in `slice_keys`.

| Metric | Definition |
|---|---|
| `latency_total_ms` p50 / p95 / p99 | percentiles of `total_ms` |
| `retrieval_ms` / `tool_ms` / `llm_ms` p95 | per-span-type tail latency |
| `cost_usd` mean | average per-request cost |
| `cost_usd` p95 | tail cost per request |
| `tail_cost_ratio` | `p95(cost_usd) / p50(cost_usd)` |
| `per_tool_overhead_ms` | `tool_ms / tool_count` mean, by tool name |
| `cost_per_1k_usd` | `1000 * sum(cost_usd) / count(trace_id)` |

A `tail_cost_ratio > 3.0` means a small share of traces drives most of the spend; route to the cost-waste section below.

## Gate-Input Thresholds

These are the values `defining-release-gates` reads. Bake them into the Candidate vs Champion comparison.

```
latency_total_ms p95   Candidate ≤ Champion * 1.10
cost_per_1k_usd        Candidate ≤ Champion * 1.15
```

Per-slice ceilings use the same multipliers, applied per `slice_keys` value with ≥30 traces in both runs. Slices below 30 traces emit a warning, not a failure.

## Cost Waste Patterns

When `tail_cost_ratio > 3.0`, `cost_per_1k_usd` regresses, or `total_ms` p95 regresses, inspect these three patterns first.

### 1. Oversized retrieval contexts

Look for: `prompt_tokens` p95 > 4× p50 on `LLM` spans whose parent is a retriever; retrieval spans returning more chunks than the prompt template uses; chunks concatenated into the prompt verbatim instead of summarised. Fix by capping `top_k`, deduping, and trimming chunks before prompt assembly.

### 2. Over-eager tool retries

Look for: traces where the same `span.name` (TOOL) appears ≥3 times with the same input args; `tool_ms` dominates `total_ms`; tool spans with `status=ERROR` followed by identical retries inside the same trace. Fix by adding deterministic backoff caps and surfacing tool errors to the planner instead of silently retrying.

### 3. Multi-hop supervisor chains with redundant sub-agent calls

Look for: Supervisor traces where two sub-agent spans share the same `attributes["supervisor.route"]` within one trace; sub-agents that re-issue the same retrieval the Supervisor already executed; route depth > 2 on simple intents. Fix by adding a route-deduplication check in the Supervisor and passing already-retrieved context down instead of re-retrieving.

## Use when

- Computing the Champion latency p95 and cost-per-1k baselines that `defining-release-gates` requires.
- Diagnosing a Candidate that regressed on tail latency or cost-per-1k.
- Production monitor flagged a `tail_cost_ratio` or `total_ms` p95 alert on the Inference Table.
- A Supervisor surface needs per-route latency and cost decomposition before promotion.

## Do not use when

- MLflow tracing is not enabled — route to `mlflow:tracing` first.
- The Foundation Model price table `<catalog>.<schema>.fm_endpoint_pricing` does not exist — create it before computing cost.
- The regression is a quality regression — route to `analyzing-trace-failures` or the surface-specific evaluator.
- The user wants per-token billing reconciliation against AI Gateway billing — defer to Databricks billing surfaces; this skill produces eval-time estimates, not invoices.

## Composes with

- mlflow:tracing — span schema, `mlflow.search_traces`, `start_time_ns` / `end_time_ns` / `attributes`
- mlflow:genai-evaluate — invocation site for `latency_total_ms` and `cost_usd` scorers
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- databricks:inference-tables — production trace source for the SQL aggregation
- databricks:unity-catalog — governance for `fm_endpoint_pricing` and `latency_cost_v<n>`
- databricks:asset-bundles — schedules the hourly aggregation job

## Output

Return:

1. The two registered scorers (`latency_total_ms`, `cost_usd`) wired into a `mlflow.genai.evaluate` call.
2. The `<catalog>.<schema>.latency_cost_v<n>` table DDL plus the aggregation SQL above with catalog and schema substituted.
3. The metric set (p50/p95/p99 latency, mean/p95 cost, tail-cost ratio, per-tool overhead, per-slice splits) computed from the latest run.
4. A two-line gate block (latency p95 ≤ Champion * 1.10, cost/1k ≤ Champion * 1.15) ready to paste into `defining-release-gates`.
5. A waste-pattern findings list naming the three patterns above with concrete trace IDs as evidence when present.

## Anti-Patterns

- Reporting mean latency only; tails drive user-perceived slowness
- Imputing missing `mlflow.chat.usage.*` values to zero instead of flagging coverage
- Joining cost against a single current price row instead of `version_effective_at`
- Computing cost in a notebook instead of a governed UC Delta table
- Allowing latency or cost regressions because a quality scorer improved, with no explicit ceiling
- Sampling traces only from one tenant or route when computing baselines
- Treating Supervisor sub-agent calls as one span; bucket them per route
- Hand-rolled span timestamps in seconds instead of nanoseconds
- Recomputing per-trace metrics inline at gate time instead of reading `latency_cost_v<n>`
- Inferring `model_name` from the endpoint name string instead of the span attribute

## Example prompts

- "Produce the Champion latency p95 and cost/1k baseline for our Knowledge Assistant."
- "Our Candidate is 8% faster but cost/1k is 20% higher — which gate should fail?"
- "The Inference Table monitor flagged tail-cost-ratio above 4. Where is the spend going?"
- "Wire latency_total_ms and cost_usd scorers into our nightly evaluate run."
- "Decompose Supervisor cost by route for the last 24 hours."
