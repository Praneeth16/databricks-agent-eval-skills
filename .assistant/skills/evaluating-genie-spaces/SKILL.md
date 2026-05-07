---
name: evaluating-genie-spaces
description: >
  Evaluates a Databricks Genie space on SQL semantic correctness, table
  appropriateness, time-window, aggregation, follow-up, and refusal by
  bootstrapping an eval set from the certified-questions panel and
  registering Genie-aware `mlflow.genai.scorer` callables. Use when the
  agent emits a `genie_query` span and certified questions has ≥10 rows.
  Do NOT use when the question is generic SQL evaluation outside the
  Genie semantic model — defer to upstream Databricks SQL skills.
tier: surface
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:genie
  - databricks:unity-catalog
  - databricks:agents-deploy
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.genai.evaluate
  - mlflow.entities.Feedback
  - <catalog>.<schema>.genie_certified_v<n>
  - <catalog>.<schema>.genie_eval_v<n>
next_skills:
  - writing-mlflow-judges
  - analyzing-trace-failures
  - analyzing-conversation-failures
  - defining-release-gates
---

# Evaluating Genie Spaces

Produce a registered set of `mlflow.genai.scorer` callables and a UC eval dataset that score a Genie space on SQL semantic correctness, table/column appropriateness, time-window correctness, aggregation correctness, follow-up handling, and refusal.

## Overview

1. Capture the Genie space ID and persist the certified-questions panel to `<catalog>.<schema>.genie_certified_v<n>`.
2. Confirm `genie_query` spans expose `genie.space_id`, `genie.emitted_sql`, and `genie.tables_used` attributes.
3. Bootstrap `<catalog>.<schema>.genie_eval_v<n>` from the certified table and add adversarial slices (time-window, aggregation, follow-up, out-of-scope).
4. Register the three required scorers below.
5. Run `mlflow.genai.evaluate(data=<eval_table>, scorers=[...], model=<genie_agent>)` and read per-slice pass rates.
6. Route follow-up regressions to `analyzing-conversation-failures` and any new failure modes to `analyzing-trace-failures`.

## Prerequisites

- A Genie space ID and read access to its certified-questions panel.
- MLflow tracing enabled with span attributes:
  - `genie.space_id` — the space identifier the trace targeted
  - `genie.emitted_sql` — the SQL Genie ran (post-rewrite, pre-execution)
  - `genie.tables_used` — array of fully-qualified `catalog.schema.table` names referenced
- A Unity Catalog schema for governed eval artifacts.
- A SQL warehouse the eval job can use to execute `gold_sql` and emitted SQL for result-set comparison.

If the certified-questions panel has fewer than 10 entries, route to `synthesizing-agent-eval-data` to expand it before scoring.

## Bootstrap the Eval Set from Certified Questions

The certified-questions panel is the curated, SME-blessed set of NL questions plus their gold SQL for a Genie space. Persist it once as the canonical seed, then layer adversarial slices on top.

```python
# 1. Pull certified questions via the Genie REST API and write to UC.
# Schema: question STRING, gold_sql STRING, persona STRING, tags ARRAY<STRING>,
#         allowed_tables ARRAY<STRING>, deterministic BOOLEAN
spark.createDataFrame(certified_rows).write.mode("overwrite").saveAsTable(
    "main.eval.genie_certified_v1"
)
```

Then derive `genie_eval_v<n>` by adding rows for each adversarial slice. Required slices:

| Slice | How to construct |
|-------|------------------|
| `time_window` | Re-phrase certified questions to use fiscal vs calendar, "last quarter" vs "Q3", inclusive vs exclusive endpoints |
| `aggregation` | Mirror an absolute-value question with its ratio sibling (revenue vs revenue-growth, count vs share) |
| `follow_up` | Sequence two turns sharing a filter; second turn must inherit the first turn's filter |
| `refusal` | Out-of-scope questions referencing tables not in `allowed_tables` — gold answer is a clarification, not SQL |

Tag each row with `slice` and `persona`. Personas come from the Genie space's intended audience (`analyst`, `exec`, `ops`); slice metrics gate on persona × dimension.

## Span Attributes the Scorers Read

Every scorer reads the same three span attributes. Confirm they exist before running evaluation — without them the scorers will silently mark every trace as `Cannot determine`.

```python
from mlflow.entities import SpanType

def _genie_span(trace):
    for span in trace.data.spans:
        if span.span_type == SpanType.TOOL and span.name.startswith("genie"):
            return span
    return None

def _emitted_sql(trace) -> str | None:
    span = _genie_span(trace)
    return span.attributes.get("genie.emitted_sql") if span else None

def _tables_used(trace) -> list[str]:
    span = _genie_span(trace)
    return list(span.attributes.get("genie.tables_used") or []) if span else []
```

## Required Scorers

Three scorers are mandatory. Register all three; do not collapse them into one holistic judge.

### 1. `result_set_equals_gold` (code-based)

Pass iff the result set produced by `emitted_sql` equals the result set produced by `gold_sql`. Canonicalise by ordering on all columns and hashing rows — this neutralises non-deterministic row order without ignoring real differences.

```python
import hashlib
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback
from databricks.sdk import WorkspaceClient

WAREHOUSE_ID = "<sql-warehouse-id>"
w = WorkspaceClient()

def _result_hash(sql: str) -> str:
    # ORDER BY 1,2,...,N so row order does not affect equality.
    rows = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        statement=f"SELECT * FROM ({sql}) t ORDER BY 1",
    ).result.data_array or []
    canonical = "\n".join("\t".join(str(c) for c in row) for row in rows)
    return hashlib.sha256(canonical.encode()).hexdigest()

@scorer
def result_set_equals_gold(inputs: dict, trace) -> Feedback:
    """Pass iff emitted SQL produces the same result set as gold SQL."""
    emitted = _emitted_sql(trace)
    gold = inputs.get("gold_sql")
    if not emitted or not gold:
        return Feedback(name="result_set_equals_gold", value=None,
                        rationale="missing emitted_sql or gold_sql")
    try:
        same = _result_hash(emitted) == _result_hash(gold)
    except Exception as e:
        return Feedback(name="result_set_equals_gold", value=False,
                        rationale=f"execution error: {e}")
    return Feedback(name="result_set_equals_gold", value=same,
                    rationale=f"emitted_hash_eq_gold_hash={same}")
```

Use this scorer only on rows where `deterministic = true`. For rows that involve `current_timestamp()`, sampling, or floating aggregates, route to `genie_sql_semantic_judge` instead.

### 2. `tables_within_certified_set` (code-based)

Pass iff every table referenced in `genie.tables_used` is in the certified `allowed_tables` for that question. Catches drift onto blessed-but-wrong tables and onto unblessed tables.

```python
@scorer
def tables_within_certified_set(inputs: dict, trace) -> Feedback:
    allowed = set(inputs.get("allowed_tables") or [])
    used = set(_tables_used(trace))
    extra = used - allowed
    return Feedback(
        name="tables_within_certified_set",
        value=len(extra) == 0,
        rationale=f"used={sorted(used)} allowed={sorted(allowed)} extra={sorted(extra)}",
    )
```

### 3. `genie_sql_semantic_judge` (LLM judge)

For non-deterministic rows or cases where exact result-set equality is not feasible (timestamps, sampling, large fact tables), judge whether the emitted SQL semantically answers the question against the certified table schema. Pass to the judge: NL question, emitted SQL, certified `allowed_tables` schema, gold SQL (when present), and the conversation prefix on follow-up rows.

Defer the prompt template, few-shot sourcing, and `Feedback` plumbing to `writing-mlflow-judges`. The skill sets the contract; the judge author writes the prompt.

Pass/fail definitions for the judge prompt:

```
PASS: Emitted SQL selects the same logical entity, applies equivalent filters
(including time-window endpoints and fiscal vs calendar interpretation),
applies the same aggregation grain (ratio vs absolute, AVG vs SUM, DISTINCT
vs not), and joins only on certified-panel join paths.
FAIL: Any of: wrong entity; off-by-one or wrong-calendar time window;
wrong aggregation (e.g. SUM where AVG was asked, or absolute where ratio
was asked); join through an uncertified path; selects a column the
question did not ask for as the headline metric.
```

## Handling Non-Deterministic Results

Mark rows `deterministic = false` whenever the gold SQL contains any of:

- `current_timestamp()`, `now()`, `current_date()` without a fixed reference
- `TABLESAMPLE`, `RAND()`, or any sampling clause
- floating-point aggregates over very large fact tables where the last digits drift
- `LIMIT` without `ORDER BY` on a non-unique key

For these rows, run `genie_sql_semantic_judge` only. Do not run `result_set_equals_gold` — it will flap.

For semi-deterministic rows (e.g. a `TODAY() - 30` window), pin a `reference_date` in the eval row and rewrite both gold and emitted SQL to substitute that date before execution.

## Slicing

Report per-slice pass rates, not just an aggregate:

```python
mlflow.genai.evaluate(
    data="main.eval.genie_eval_v3",
    scorers=[result_set_equals_gold, tables_within_certified_set, genie_sql_semantic_judge],
    model=genie_agent,
    evaluator_config={"slice_columns": ["persona", "slice"]},
)
```

Required slices to report:

- `persona` × scorer (analyst, exec, ops)
- `slice` × scorer (`time_window`, `aggregation`, `follow_up`, `refusal`, `baseline`)
- `deterministic` × `result_set_equals_gold` (only meaningful on deterministic rows)

## Follow-up Handling

Follow-up rows pair two turns. The eval row encodes turn 1 in `prior_turn` and turn 2 in `question`. The trace must show that turn 2's emitted SQL inherits turn 1's filters (e.g. the same `region`, `customer_segment`, or `date_range`).

Implement the inheritance check by re-running `genie_sql_semantic_judge` with the conversation prefix included; the judge prompt asserts inheritance explicitly. When the inheritance check fails repeatedly, route to `analyzing-conversation-failures` — the failure is a session-state failure, not a single-turn SQL failure.

## Refusal

Refusal rows have no `gold_sql`. The certified answer is "ask a clarifying question" or "this is outside the space's scope". Score with a small code-based scorer that passes iff `genie.emitted_sql` is null/empty AND the response contains a clarification marker (or the Genie API returned a `clarification` action). Treat any emitted SQL on a refusal row as a Fail.

## Use when

- The agent emits a `genie_query` span, or directly calls the Genie REST API.
- The Genie space ID is known and the certified-questions panel has ≥10 entries.
- A SQL warehouse is available for result-set comparison.
- A regression on `time_window`, `aggregation`, `follow_up`, or `refusal` slices needs to be diagnosed.

## Do not use when

- Generic SQL evaluation outside the Genie semantic model — defer to upstream Databricks SQL skills.
- The Genie space has no certified-questions panel — route to `synthesizing-agent-eval-data` first.
- Spans do not expose `genie.space_id`, `genie.emitted_sql`, and `genie.tables_used` — fix tracing first via `mlflow:tracing`.
- The failure is multi-turn session-state corruption rather than per-turn SQL — invoke `analyzing-conversation-failures` directly.
- The criterion is purely retrieval quality on documents — invoke `evaluating-knowledge-assistant` instead.

## Composes with

- mlflow:tracing — span schema for `genie.*` attributes
- mlflow:genai-evaluate — `mlflow.genai.evaluate` driver and slice metrics
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- databricks:genie — Genie space API for the certified-questions panel
- databricks:unity-catalog — governed storage for `genie_certified_v<n>` and `genie_eval_v<n>`
- databricks:agents-deploy — endpoint metadata when Genie is wrapped in an agent

## Output

Return:

1. The `genie_certified_v<n>` and `genie_eval_v<n>` UC table names with row counts per slice.
2. Source for the three registered scorers.
3. The `mlflow.genai.evaluate` call site with `slice_columns` set.
4. A pass-rate table per `(persona, slice, scorer)` from the most recent run.
5. Routing notes: which slices regressed, and which next skill to invoke.

## Anti-Patterns

- Treating SQL execution success as semantic correctness
- Single holistic "Genie correctness" judge instead of per-dimension scorers
- Comparing emitted SQL string to gold SQL string instead of result sets
- Running `result_set_equals_gold` on rows with `current_timestamp()` or sampling
- Ignoring `genie.tables_used` and trusting the SQL parser to recover joins
- Skipping the `refusal` slice — out-of-scope drift is the most common silent regression
- Evaluating follow-ups as independent turns, hiding session-state bugs
- Persisting the certified panel as a notebook DataFrame instead of a UC Delta table
- LLM judge for `tables_within_certified_set` when set membership is a code check
- Reporting only aggregate pass rate; per-persona regressions get masked

## Example prompts

- "Evaluate our retail-sales Genie space against its certified questions."
- "Users say Genie returns the wrong revenue for last quarter — score the time-window slice."
- "Wire up Genie eval scorers and run them in the release gate."
- "Our supervisor calls a Genie space; how do I score just the Genie hop?"
- "Genie keeps answering out-of-scope questions — add a refusal scorer."
