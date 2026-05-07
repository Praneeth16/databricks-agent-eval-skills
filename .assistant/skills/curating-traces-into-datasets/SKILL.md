---
name: curating-traces-into-datasets
description: >
  Turns MLflow traces, Review App assessments, and Inference Table failures
  into governed UC Delta eval datasets versioned
  `<catalog>.<schema>.eval_dataset_v<n>` with explicit splits, slices, and
  lineage. Use when labeled traces exist and `mlflow.genai.evaluate` needs a
  durable governed input. Do NOT use when no traces or labels exist (run
  `analyzing-trace-failures` or `synthesizing-agent-eval-data` first), or for
  ad-hoc one-shot scoring.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:registry
  - databricks:review-app
  - databricks:inference-tables
  - databricks:unity-catalog
databricks_artifacts:
  - mlflow.search_traces
  - mlflow.entities.Assessment
  - <catalog>.<schema>.eval_dataset_v<n>
next_skills:
  - writing-mlflow-judges
  - calibrating-judges-with-human-feedback
  - defining-release-gates
  - setting-up-production-monitoring
---

# Curating Traces Into Datasets

Build a versioned UC Delta eval dataset from MLflow traces, Review App assessments, and Inference Table rows. The output is the input contract for `mlflow.genai.evaluate`.

## Overview

1. Confirm prerequisites: an MLflow experiment with traces, a labeled-traces table from `analyzing-trace-failures` (or Review App assessments), and a target UC catalog/schema.
2. Pick the dataset family (golden, regression, failure, slice, production-sampled).
3. Pull rows from the three sources via `mlflow.search_traces`, `mlflow.entities.Assessment`, and the Inference Table.
4. Project to the canonical eval-row schema and assign `split` per the policy below.
5. MERGE into `<catalog>.<schema>.eval_dataset_v<n>` keyed on `request_id`. Never overwrite a prior `_v<n>`.
6. Set table properties for lineage (`source_experiment_id`, `taxonomy_version`, `created_by`, `parent_dataset`).
7. Verify size targets per split and slice; route to `synthesizing-agent-eval-data` if a slice is undersized.

## Prerequisites

- MLflow experiment with traces reachable via `mlflow.search_traces(experiment_ids=[...])`.
- At least one of: `<catalog>.<schema>.labeled_traces_v<n>` from `analyzing-trace-failures`; Review App assessments on the experiment; an Inference Table fed by the serving endpoint with `auto_capture_config.enabled = true`.
- Write access to the target UC catalog/schema.
- A failure taxonomy version pinned (`taxonomy_version` from `labeled_traces_v<n>`).

If labels do not exist, stop and route to `analyzing-trace-failures`. Do not synthesize labels here.

## Dataset Families

One table per family. Families do not mix in a single `_v<n>`.

| Family | Contents | Primary use |
|---|---|---|
| `eval_dataset_golden_v<n>` | curated correct examples, SME-verified Pass | regression baseline; judge train/dev/test |
| `eval_dataset_regression_v<n>` | failures already fixed in a prior release | catch re-introduced bugs |
| `eval_dataset_failure_v<n>` | open failures (`verdict='fail'`, no fix shipped) | drives the next fix cycle |
| `eval_dataset_slice_<key>_v<n>` | rows for one slice (tenant, region, language, doc type) | per-slice pass-rate metrics |
| `eval_dataset_production_sampled_v<n>` | rolling sample from the Inference Table | drift and freshness monitoring |

## Canonical Eval-Row Schema

Every eval-dataset table has these columns. Add slice columns only via `slice_keys MAP<STRING,STRING>`; do not invent ad-hoc columns.

| Column | Type | Notes |
|---|---|---|
| `request_id` | STRING | MERGE key; from `trace.info.request_id` or Inference Table `databricks_request_id` |
| `inputs` | STRING (JSON) | request payload as serialized JSON |
| `expected_response` | STRING | full reference answer; NULL if only facts known |
| `expected_facts` | ARRAY<STRING> | atomic facts that must appear; checked by judges |
| `expected_retrieved_context` | ARRAY<STRUCT<doc_uri:STRING, content:STRING>> | gold chunks for retrieval scorers |
| `slice_keys` | MAP<STRING,STRING> | tenant, region, language, doc_type, surface |
| `failure_mode` | STRING | category ID from `labeled_traces_v<n>`; NULL if pass |
| `split` | STRING | one of `train`, `dev`, `test`, `golden`, `regression` |
| `source` | STRING | one of `production`, `review_app`, `synthetic` |
| `created_at` | TIMESTAMP | row creation time |
| `labeler_id` | STRING | Databricks username or `synthetic:<generator>` |

## Split Assignment Policy

Splits drive judge calibration. Hash `request_id` deterministically and assign by percentile:

- `train` ≤ 20% — few-shot examples for LLM judges (see `writing-mlflow-judges`)
- `dev` 10% — judge prompt iteration
- `test` 10–15% — final TPR/TNR in `calibrating-judges-with-human-feedback`
- remainder — held back as regression candidates or unused

`golden` and `regression` families ignore the percentile rule: every row in those families is `split='golden'` or `split='regression'`.

```python
import hashlib
def assign_split(request_id: str) -> str:
    h = int(hashlib.sha256(request_id.encode()).hexdigest(), 16) % 100
    if h < 20: return "train"
    if h < 30: return "dev"
    if h < 45: return "test"
    return "unused"
```

Never re-hash across versions; keep the same `request_id → split` mapping when promoting `_v<n>` to `_v<n+1>`.

## Building the Dataset (worked example)

Failure dataset for a Knowledge Assistant. Sources: MLflow traces, Review App assessments, Inference Table with `auto_capture_config.enabled = true`.

```python
import json, hashlib
import mlflow
from pyspark.sql import functions as F, types as T
from databricks.sdk import WorkspaceClient

EXPERIMENT_ID = "1234567890"
LABELED = "main.eval.labeled_traces_v3"
INF_TABLE = "main.serving.ka_endpoint_inference"
TARGET    = "main.eval.eval_dataset_failure_v4"
PARENT    = "main.eval.eval_dataset_failure_v3"

# 1. Pull failing traces from the labeled set.
traces = mlflow.search_traces(
    experiment_ids=[EXPERIMENT_ID],
    filter_string="attributes.status = 'OK'",
    max_results=5000,
    return_type="pandas",
)
labels = spark.table(LABELED).filter("verdict = 'fail'").toPandas()
joined = traces.merge(labels, left_on="request_id", right_on="trace_id")

# 2. Pull Review App assessments (mlflow.entities.Assessment) for the same traces.
assessments = mlflow.search_assessments(
    experiment_ids=[EXPERIMENT_ID],
    filter_string="source.source_type = 'HUMAN'",
)
expected_by_req = {
    a.trace_id: a.expectation for a in assessments if a.expectation is not None
}

# 3. Pull production thumbs-down rows from the Inference Table.
inf = (spark.table(INF_TABLE)
       .filter("response.feedback.thumbs_down = true")
       .selectExpr("databricks_request_id as request_id",
                   "request as inputs",
                   "response.choices[0].message.content as response",
                   "client_request_id"))

# 4. Project to canonical schema.
def to_row(r):
    rid = r["request_id"]
    return {
        "request_id": rid,
        "inputs": json.dumps(r["request"]),
        "expected_response": expected_by_req.get(rid, {}).get("response"),
        "expected_facts": expected_by_req.get(rid, {}).get("facts", []),
        "expected_retrieved_context": expected_by_req.get(rid, {}).get("chunks", []),
        "slice_keys": {"surface": "knowledge_assistant",
                       "tenant": r.get("tenant", "unknown"),
                       "language": r.get("language", "en")},
        "failure_mode": r["failure_mode"],
        "split": assign_split(rid),
        "source": "review_app" if rid in expected_by_req else "production",
        "created_at": F.current_timestamp(),
        "labeler_id": r["labeler_id"],
    }

new_df = spark.createDataFrame([to_row(r) for _, r in joined.iterrows()])

# 5. MERGE into the new version. Never overwrite prior _v<n>.
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {TARGET} (
  request_id STRING, inputs STRING, expected_response STRING,
  expected_facts ARRAY<STRING>,
  expected_retrieved_context ARRAY<STRUCT<doc_uri:STRING, content:STRING>>,
  slice_keys MAP<STRING,STRING>,
  failure_mode STRING, split STRING, source STRING,
  created_at TIMESTAMP, labeler_id STRING
) USING DELTA
""")

new_df.createOrReplaceTempView("incoming")
spark.sql(f"""
MERGE INTO {TARGET} t USING incoming s
ON t.request_id = s.request_id
WHEN MATCHED THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *
""")

# 6. Carry forward rows from the prior version that are not in incoming.
spark.sql(f"""
INSERT INTO {TARGET}
SELECT * FROM {PARENT}
WHERE request_id NOT IN (SELECT request_id FROM {TARGET})
""")

# 7. Tag lineage via table properties.
spark.sql(f"""
ALTER TABLE {TARGET} SET TBLPROPERTIES (
  'eval.source_experiment_id' = '{EXPERIMENT_ID}',
  'eval.parent_dataset'       = '{PARENT}',
  'eval.taxonomy_version'     = '3',
  'eval.family'               = 'failure',
  'eval.created_by'           = current_user()
)
""")
```

Equivalent SQL-only path (when traces are already exported to a Delta table by upstream tracing):

```sql
CREATE OR REPLACE TABLE main.eval.eval_dataset_failure_v4 AS
SELECT
  t.request_id,
  to_json(t.request)                AS inputs,
  a.expected_response,
  a.expected_facts,
  a.expected_chunks                 AS expected_retrieved_context,
  map('surface','knowledge_assistant','tenant',t.tenant,'language',t.language) AS slice_keys,
  l.failure_mode,
  CASE
    WHEN abs(hash(t.request_id)) % 100 <  20 THEN 'train'
    WHEN abs(hash(t.request_id)) % 100 <  30 THEN 'dev'
    WHEN abs(hash(t.request_id)) % 100 <  45 THEN 'test'
    ELSE 'unused'
  END                                AS split,
  CASE WHEN a.assessment_id IS NOT NULL THEN 'review_app' ELSE 'production' END AS source,
  current_timestamp()               AS created_at,
  coalesce(a.labeler_id, l.labeler_id) AS labeler_id
FROM main.tracing.traces_export t
JOIN main.eval.labeled_traces_v3 l ON l.trace_id = t.request_id
LEFT JOIN main.review_app.assessments a ON a.trace_id = t.request_id
WHERE l.verdict = 'fail';
```

## Versioning

- Every change creates a new `_v<n+1>` table. Never overwrite a prior `_v<n>`.
- Set `eval.parent_dataset` table property to the prior version.
- Set `eval.source_experiment_id` to the MLflow experiment, and `eval.taxonomy_version` to the labeled-traces version. Tag the MLflow run that evaluates against this dataset via `mlflow.set_tags({"eval.dataset": "<catalog>.<schema>.eval_dataset_v<n>", "eval.taxonomy_version": "<v>"})`.
- Bump the version when: schema changes, taxonomy revision, slice-key set changes, or ≥10% of rows change.

## Size Targets

Required minimums per family. Aligns with `writing-mlflow-judges` and `calibrating-judges-with-human-feedback`:

- ≥100 traces total per dataset for error-analysis saturation
- ≥50 Pass and ≥50 Fail per judge in the `test` split
- ≥30 examples per slice (`slice_keys` value group)
- ≥20 examples in `train` per failure mode for few-shot pools

If a slice falls below 30, route to `synthesizing-agent-eval-data` rather than oversampling.

## Inference Table Source

Enable at endpoint creation:

```python
WorkspaceClient().serving_endpoints.update_config(
    name="ka-endpoint",
    auto_capture_config={"enabled": True,
                         "catalog_name": "main",
                         "schema_name": "serving",
                         "table_name_prefix": "ka_endpoint"},
)
```

Filter rows for curation:

- thumbs-down: `response.feedback.thumbs_down = true`
- guardrail-flagged: `response.guardrails.blocked = true`
- high-latency: `execution_time_ms > p95`
- random rolling: `where date >= current_date() - 7` then `tablesample (1 percent)`

## Use when

- Labeled traces exist in `<catalog>.<schema>.labeled_traces_v<n>` and you need an evaluable dataset.
- Review App assessments accumulated and have not been promoted to a governed table.
- Production failures (Inference Table thumbs-down, guardrail flags) need to become regression rows.
- A new release requires a `_v<n+1>` dataset before `mlflow.genai.evaluate` runs.

## Do not use when

- No traces and no labels exist — run `analyzing-trace-failures` first.
- Coverage gaps require synthetic adversarial inputs — route to `synthesizing-agent-eval-data`.
- The user only needs one-off scoring with no governance — use `mlflow.genai.evaluate(data=df_in_memory, ...)` directly.
- The user wants UC mechanics — defer to `databricks:unity-catalog`.

## Composes with

- mlflow:tracing — `mlflow.search_traces` and trace schema
- mlflow:genai-evaluate — downstream consumer of the curated dataset
- mlflow:registry — pinning datasets to model versions via tags
- databricks:review-app — `mlflow.entities.Assessment` source for expectations
- databricks:inference-tables — production failure source via `auto_capture_config`
- databricks:unity-catalog — governed Delta table storage and ACLs

## Output

Return:

1. The fully-qualified UC table name written and its row count by `split` and `failure_mode`.
2. The `eval.*` table properties set (parent, source experiment, taxonomy version, family).
3. Slice coverage report: rows per slice; flag any below 30.
4. The next skill to invoke (`writing-mlflow-judges`, `calibrating-judges-with-human-feedback`, or `synthesizing-agent-eval-data`) and the rationale.

## Anti-Patterns

- Overwriting `eval_dataset_v<n>` instead of creating `_v<n+1>`.
- Storing eval rows as CSV in DBFS or as a notebook-local DataFrame.
- Mixing dataset families in one table (golden + failure together).
- Re-hashing `request_id → split` between versions and breaking calibration.
- Promoting raw thumbs-down rows to `golden` without SME verification.
- Including PII or regulated data without explicit governance approval.
- Curating only failures and reporting pass rate against a 100% failure set.
- Inventing slice columns instead of using `slice_keys MAP<STRING,STRING>`.
- Skipping lineage table properties so the dataset cannot be traced to its experiment.
- Using `expected_response` strict equality when `expected_facts` is the right contract.
- Sampling fewer than 30 rows for a slice and reporting per-slice metrics anyway.
- Promoting the same trace into both `train` and `test` splits.

## Example prompts

- "Promote our labeled_traces_v3 failures into a governed eval dataset."
- "Build the regression set from last release's fixed bugs."
- "Curate a per-tenant slice dataset from the Knowledge Assistant inference table."
- "Roll up the past 7 days of production thumbs-down into eval_dataset_failure_v5."
- "Create the golden dataset our judges will calibrate against."
