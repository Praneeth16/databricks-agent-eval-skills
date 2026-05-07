---
name: setting-up-production-monitoring
description: >
  Provisions live monitoring for a deployed Databricks agent: Inference Table
  capture, sampled `mlflow.genai.evaluate` scorer job, Lakehouse Monitoring
  profile + drift, AI/BI dashboard, SQL alerts, failure-to-dataset loop. Use
  when the agent is behind a serving endpoint and calibrated scorers exist.
  Do NOT use when no endpoint exists, scorers are uncalibrated, or the agent
  runs only in offline notebooks.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:inference-tables
  - databricks:lakehouse-monitoring
  - databricks:asset-bundles
  - databricks:model-serving
  - databricks:unity-catalog
databricks_artifacts:
  - serving_endpoints.update_config
  - auto_capture_config
  - lakehouse-monitor-on-inference-table
  - mlflow.genai.evaluate
  - mlflow.log_metrics
  - databricks-asset-bundle-job
  - lakeview-dashboard
  - databricks-sql-alert
next_skills:
  - defining-release-gates
  - curating-traces-into-datasets
  - calibrating-judges-with-human-feedback
---

# Setting Up Production Monitoring

Provision a closed-loop monitor for a deployed Databricks agent: capture every request via Inference Tables, score a stratified sample on a schedule, surface profile and drift signals via Lakehouse Monitoring, publish a Lakeview dashboard, alert on threshold breaches, and MERGE judge-failed rows into the next-version eval dataset.

## Overview

1. Enable Inference Table capture on the serving endpoint via `serving_endpoints.update_config(auto_capture_config=...)`.
2. Register a Lakehouse Monitor on the inference table (`profile` + `drift` analysis) with the headline scorer columns and slice columns as `slicing_exprs`.
3. Deploy a scheduled Databricks Asset Bundle job that samples the inference table by slice, runs `mlflow.genai.evaluate` with calibrated scorers, applies Rogan-Gladen bias correction (TPR/TNR from `calibrating-judges-with-human-feedback`), and writes per-slice aggregates back to the run via `mlflow.log_metrics`.
4. Publish a Lakeview dashboard pinning trace volume, judge pass rate (corrected), latency p50/p95, cost/1k, and Champion-vs-current regression delta.
5. Wire Databricks SQL Alerts on the monitor's metric tables for pass-rate regressions, drift score, latency p95, and freshness.
6. MERGE rows where any judge returned Fail or a guardrail flagged the request into `<catalog>.<schema>.eval_dataset_v<n>` (failure split). Hand off to `curating-traces-into-datasets` for promotion.
7. Confirm release-gate handoff: monitor freshness ≤ 7 days, alert thresholds documented, dashboard URL recorded — these are the inputs `defining-release-gates` reads.

## Prerequisites

- A registered model behind a Databricks model serving endpoint (`databricks:agents-deploy`).
- Calibrated scorers from `calibrating-judges-with-human-feedback` with TPR ≥ 0.8 and TNR ≥ 0.8 recorded in a UC table — the scorer aggregate correction reads them.
- Slice columns defined by `analyzing-trace-failures` (tenant, route, tool, language, surface).
- A UC catalog and schema for monitoring assets: `<catalog>.<schema>.inference_table`, `<catalog>.<schema>.eval_dataset_v<n>`, `<catalog>.<schema>.judge_calibration`.
- Permission to write Lakehouse Monitor configs and create AI/BI dashboards in the workspace.

## Enable Inference Table Capture

Use `serving_endpoints.update_config` once per endpoint. The capture target is a UC Delta table that the monitor and the sampled-scorer job both read.

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import AutoCaptureConfigInput, EndpointCoreConfigInput

w = WorkspaceClient()
w.serving_endpoints.update_config(
    name="agent_endpoint",
    auto_capture_config=AutoCaptureConfigInput(
        enabled=True,
        catalog_name="main",
        schema_name="agent_monitoring",
        table_name_prefix="agent_endpoint",  # → main.agent_monitoring.agent_endpoint_payload
    ),
)
```

The resulting table is append-only with `request`, `response`, `request_metadata`, `databricks_request_id`, `client_request_id`, and `timestamp_ms`. Trace IDs flow through `databricks_request_id`.

## Lakehouse Monitor (Profile + Drift)

Register one `InferenceLog` monitor on the payload table. `slicing_exprs` must enumerate the same slice columns the eval dataset uses; otherwise dashboard slices will not align with release-gate slices.

```python
from databricks.sdk.service.catalog import (
    MonitorInferenceLog, MonitorInferenceLogProblemType, MonitorMetric, MonitorMetricType
)

w.quality_monitors.create(
    table_name="main.agent_monitoring.agent_endpoint_payload_scored",
    inference_log=MonitorInferenceLog(
        timestamp_col="timestamp_ms",
        granularities=["1 hour", "1 day"],
        model_id_col="model_version",
        prediction_col="response_text",
        problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
        label_col="judge_overall_pass",  # written by the sampled-scorer job
    ),
    output_schema_name="main.agent_monitoring",
    slicing_exprs=["tenant", "route", "tool", "language"],
    schedule={"quartz_cron_expression": "0 0 * * * ?", "timezone_id": "UTC"},
)
```

The monitor produces `_profile_metrics` and `_drift_metrics` tables in the output schema. Read pass-rate-per-slice, drift score, and freshness from these.

## Sampled Scorer Job

Run `mlflow.genai.evaluate` on a stratified sample of the payload table on a cron. Stratify by tenant × route × tool to prevent one slice (typically the dominant tenant) from drowning out long-tail slices. Cap rows per slice per day to bound cost.

### Sampling policy

- Random within slice. Always include random alongside any failure-driven oversample to surface unknown issues.
- Stratify on `(tenant, route, tool)`. Cap at `MAX_PER_SLICE_PER_DAY = 200` rows. Floor at `MIN_PER_SLICE_PER_DAY = 30` if traffic permits.
- Oversample guardrail-flagged rows by 5x within their slice cap.
- Persist the sampling SQL in the bundle so the policy is auditable.

```python
import mlflow
from pyspark.sql import functions as F

SAMPLE_SQL = """
WITH ranked AS (
  SELECT *,
         ROW_NUMBER() OVER (
           PARTITION BY tenant, route, tool
           ORDER BY CASE WHEN guardrail_flag THEN 0 ELSE 1 END,
                    rand()
         ) AS rn
  FROM main.agent_monitoring.agent_endpoint_payload
  WHERE timestamp_ms >= :since_ms
)
SELECT * FROM ranked WHERE rn <= 200
"""

def run_sampled_eval(since_ms: int, scorers: list, run_name: str) -> str:
    sample_df = spark.sql(SAMPLE_SQL, args={"since_ms": since_ms}).toPandas()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("monitor_role", "production_sample")
        mlflow.genai.evaluate(data=sample_df, scorers=scorers)
        return run.info.run_id
```

### Bias-correction integration

Apply Rogan-Gladen correction to each judge's raw production pass rate using the per-judge TPR and TNR recorded in `<catalog>.<schema>.judge_calibration` by `calibrating-judges-with-human-feedback`. Do not re-derive TPR/TNR here.

```python
def rogan_gladen(observed: float, tpr: float, tnr: float) -> float:
    denom = tpr + tnr - 1.0
    if denom <= 0:
        return float("nan")  # judge worse than random; surface in dashboard
    corrected = (observed + tnr - 1.0) / denom
    return max(0.0, min(1.0, corrected))

def write_corrected_aggregates(run_id: str, raw_metrics: dict, calibration: dict):
    metrics = {}
    for judge, observed in raw_metrics.items():
        tpr, tnr = calibration[judge]["tpr"], calibration[judge]["tnr"]
        metrics[f"{judge}/pass_rate_raw"] = observed
        metrics[f"{judge}/pass_rate_corrected"] = rogan_gladen(observed, tpr, tnr)
    mlflow.log_metrics(metrics, run_id=run_id)
```

The corrected pass rate is the headline KPI on the dashboard and the input to release gates.

### Write back to monitor table

After scoring, append the sampled rows with judge verdicts to `agent_endpoint_payload_scored` (the table the monitor watches). The monitor reads `judge_overall_pass` as its label column.

```python
scored = sample_df.assign(
    judge_overall_pass=[r["overall"]["value"] for r in eval_results],
    citation_support_pass=[r["citation_support"]["value"] for r in eval_results],
)
spark.createDataFrame(scored).write.mode("append").saveAsTable(
    "main.agent_monitoring.agent_endpoint_payload_scored"
)
```

## databricks.yml Snippet

One bundle wires the sampled-scorer job and references the monitor schedule. The monitor itself is created by the deploy-time notebook above; the bundle owns the recurring eval.

```yaml
resources:
  jobs:
    agent_production_monitor:
      name: agent_production_monitor
      schedule:
        quartz_cron_expression: "0 0 */6 * * ?"  # every 6 hours
        timezone_id: UTC
      tasks:
        - task_key: sample_and_score
          notebook_task:
            notebook_path: ./notebooks/run_sampled_eval.py
            base_parameters:
              endpoint_name: agent_endpoint
              payload_table: main.agent_monitoring.agent_endpoint_payload
              scored_table: main.agent_monitoring.agent_endpoint_payload_scored
              calibration_table: main.agent_monitoring.judge_calibration
              max_per_slice: "200"
        - task_key: refresh_monitor
          depends_on: [{task_key: sample_and_score}]
          notebook_task:
            notebook_path: ./notebooks/refresh_monitor.py
            base_parameters:
              monitored_table: main.agent_monitoring.agent_endpoint_payload_scored
        - task_key: merge_failures_to_dataset
          depends_on: [{task_key: sample_and_score}]
          notebook_task:
            notebook_path: ./notebooks/merge_failures.py
            base_parameters:
              source_table: main.agent_monitoring.agent_endpoint_payload_scored
              dataset_table: main.agent_monitoring.eval_dataset_v3
```

## AI/BI (Lakeview) Dashboard

Publish one dashboard per agent endpoint. Pin five widgets, all sliced by `tenant`, `route`, `tool`, `language`. Provide the JSON template at `dashboards/agent_production_monitor.lvdash.json`:

```json
{
  "datasets": [
    {"name": "scored", "displayName": "Scored production sample",
     "queryLines": ["SELECT * FROM main.agent_monitoring.agent_endpoint_payload_scored"]},
    {"name": "profile", "displayName": "Monitor profile metrics",
     "queryLines": ["SELECT * FROM main.agent_monitoring.agent_endpoint_payload_scored_profile_metrics"]},
    {"name": "drift", "displayName": "Monitor drift metrics",
     "queryLines": ["SELECT * FROM main.agent_monitoring.agent_endpoint_payload_scored_drift_metrics"]}
  ],
  "pages": [{
    "name": "overview",
    "displayName": "Overview",
    "layout": [
      {"widget": {"name": "trace_volume",        "spec": {"viz": "line",  "y": "count(*)",                          "x": "window"}}},
      {"widget": {"name": "judge_pass_rate",     "spec": {"viz": "line",  "y": "avg(judge_overall_pass_corrected)", "x": "window", "series": "tenant"}}},
      {"widget": {"name": "latency_p50_p95",     "spec": {"viz": "line",  "y": ["percentile(latency_ms,0.5)","percentile(latency_ms,0.95)"], "x": "window"}}},
      {"widget": {"name": "cost_per_1k",         "spec": {"viz": "line",  "y": "sum(cost_usd)/sum(requests)*1000",  "x": "window"}}},
      {"widget": {"name": "regression_delta",    "spec": {"viz": "bar",   "y": "current.pass_rate - champion.pass_rate", "x": "tenant"}}}
    ]
  }]
}
```

Record the dashboard ID in `<catalog>.<schema>.monitoring_index` for the release-gate skill to pick up.

## Alerts

Use Databricks SQL Alerts on the monitor's metric tables. One alert per metric, one trigger threshold each. Every alert names a runbook URL in its body.

```sql
-- alert: pass_rate_regression
SELECT window, tenant,
       avg_judge_overall_pass_corrected AS pass_rate
FROM main.agent_monitoring.agent_endpoint_payload_scored_profile_metrics
WHERE window = (SELECT max(window) FROM main.agent_monitoring.agent_endpoint_payload_scored_profile_metrics)
  AND avg_judge_overall_pass_corrected < 0.85;

-- alert: drift_score_high
SELECT window, column_name, js_distance
FROM main.agent_monitoring.agent_endpoint_payload_scored_drift_metrics
WHERE js_distance > 0.2;

-- alert: latency_p95_breach (threshold from evaluating-latency-cost)
-- alert: monitor_freshness  (warn if last refresh > 24h, fail if > 7d)
```

The freshness alert is the gate-handoff signal: `defining-release-gates` reads it to decide whether the Candidate endpoint is safe to promote.

## Failure-to-Dataset Loop

Every job run MERGEs production failures into the failure split of the next-version eval dataset. This is the only sanctioned path from production into evals — `curating-traces-into-datasets` owns dataset versioning and PII redaction.

```sql
MERGE INTO main.agent_monitoring.eval_dataset_v3 AS tgt
USING (
  SELECT databricks_request_id AS trace_id,
         request, response, retrieved_context,
         tenant, route, tool, language,
         'failure' AS split,
         'production_monitor' AS source,
         current_timestamp() AS captured_at
  FROM main.agent_monitoring.agent_endpoint_payload_scored
  WHERE (judge_overall_pass = false OR guardrail_flag = true)
    AND timestamp_ms >= :since_ms
) AS src
ON tgt.trace_id = src.trace_id
WHEN NOT MATCHED THEN INSERT *;
```

Hand off the trace ID list to `curating-traces-into-datasets` for human relabel before the rows are eligible for the test split.

## Release-Gate Handoff

`defining-release-gates` reads three signals from this skill before allowing alias swap:

- Monitor freshness ≤ 7 days (`latest_monitor_failure_age_hours < 168`).
- Alert thresholds documented in `<catalog>.<schema>.monitoring_index` per endpoint.
- Dashboard URL recorded in `<catalog>.<schema>.monitoring_index`.

If any signal is missing, the gate fails closed.

## Composes with

- mlflow:tracing — `databricks_request_id` joins payload rows to spans
- mlflow:genai-evaluate — sampled scorer execution
- mlflow:scorers — calibrated scorer registration
- databricks:inference-tables — payload capture
- databricks:lakehouse-monitoring — profile + drift on the scored table
- databricks:asset-bundles — recurring monitor job
- databricks:model-serving — `serving_endpoints.update_config`
- databricks:unity-catalog — governed monitor and dataset tables

## Use when

- An agent is live behind a Databricks model serving endpoint and lacks production telemetry.
- Calibrated scorers exist and need to run on production samples on a schedule.
- A release gate needs an Inference Table + monitor freshness signal upstream.
- Production failures must flow back into eval datasets without a manual export.

## Do not use when

- No model serving endpoint exists — defer to `databricks:agents-deploy`.
- Scorers are uncalibrated — route to `calibrating-judges-with-human-feedback` first.
- The agent only runs in offline notebooks — there is nothing to monitor.
- The user only wants infrastructure uptime metrics — Databricks platform monitoring covers that.

## Output

Return:

1. The `serving_endpoints.update_config` call enabling the Inference Table.
2. The Lakehouse Monitor `create` call with `slicing_exprs` filled from the slice list.
3. `run_sampled_eval.py`, `refresh_monitor.py`, `merge_failures.py` notebook stubs.
4. The `databricks.yml` job definition for `agent_production_monitor`.
5. The Lakeview dashboard JSON, with dataset names and widget queries plugged in.
6. The four SQL alert definitions with thresholds plugged in.
7. A handoff note to `defining-release-gates` listing dashboard URL, monitor name, and freshness alert ID.

## Anti-Patterns

- Inference Table capture disabled but eval dataset growth expected
- Scoring 100% of production traffic instead of a stratified sample
- One slice (top tenant) consuming the entire daily sample budget
- Reporting raw judge pass rate without Rogan-Gladen correction
- Re-deriving TPR/TNR in this skill instead of reading from the calibration table
- Lakehouse Monitor without `slicing_exprs`, hiding per-slice regressions
- Dashboard widgets aggregating across versions, hiding rollout regressions
- Alert with no runbook URL in the body
- Failure-to-dataset MERGE bypassing `curating-traces-into-datasets` PII redaction
- Monitor refresh schedule slower than the alert evaluation cadence
- Wiring a release gate before monitor freshness is verified
- Scoring offline traces in this job; offline eval belongs in the release-gate job

## Example prompts

- "Stand up production monitoring for our Knowledge Assistant endpoint."
- "Wire failed production traces into eval_dataset_v3 automatically."
- "Generate the databricks.yml for a 6-hourly sampled scorer job."
- "What slicing should the Lakehouse Monitor use for our supervisor agent?"
- "Apply Rogan-Gladen correction to the production pass rate using our calibration table."
