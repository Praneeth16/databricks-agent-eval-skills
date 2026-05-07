---
name: defining-release-gates
description: >
  Defines a Champion-vs-Candidate release gate as a Databricks Asset Bundle
  job that compares two `mlflow.genai.evaluate` runs and blocks the model
  registry alias swap on threshold failure. Use when promoting a Candidate
  version behind a `Champion` alias and calibrated scorers, slice metrics,
  and latency/cost baselines exist. Do NOT use when scorers are uncalibrated,
  no slice list exists, or no Champion baseline run is available.
tier: lifecycle
composes_with:
  - mlflow:genai-evaluate
  - mlflow:registry
  - databricks:asset-bundles
  - databricks:lakehouse-monitoring
  - databricks:inference-tables
  - databricks:model-serving
databricks_artifacts:
  - mlflow.genai.evaluate
  - mlflow.search_runs
  - mlflow.set_registered_model_alias
  - databricks-asset-bundle-job
  - lakehouse-monitor-on-inference-table
next_skills:
  - setting-up-production-monitoring
  - calibrating-judges-with-human-feedback
  - evaluating-latency-cost
---

# Defining Release Gates

Produce a Databricks Asset Bundle workflow that runs `mlflow.genai.evaluate` against the `Champion` and `Candidate` model registry aliases on the same UC eval dataset, compares scorer aggregates, slice pass rates, latency, cost, and production-monitoring readiness, and only calls `set_registered_model_alias("Champion", candidate_version)` when every gate passes.

## Overview

1. Resolve the two model versions: `models:/<catalog>.<schema>.<model>@Champion` and `@Candidate`.
2. Run `mlflow.genai.evaluate` for each version against the same `<catalog>.<schema>.eval_dataset_v<n>` UC table, with the same calibrated scorer set; record both `run_id`s in MLflow tags `gate_role=champion` and `gate_role=candidate`.
3. Pull aggregates with `mlflow.search_runs` for both runs; compute per-scorer deltas, per-slice deltas, latency p95 delta, cost-per-1k delta.
4. Evaluate the gate definition (below). Any failed gate → exit non-zero, do not swap aliases.
5. Verify production-monitoring readiness on the Candidate's serving endpoint: Inference Table enabled, Lakehouse Monitor exists and is fresh.
6. On full pass, call `mlflow.set_registered_model_alias(name, "Champion", candidate_version)` and tag the Candidate run `promoted=true`.
7. On any fail, write the failing gate names to the workflow run output and exit non-zero so the `condition_task` blocks the alias swap.

## Prerequisites

- Calibrated scorers exist (TPR ≥ 0.8, TNR ≥ 0.8 from `calibrating-judges-with-human-feedback`).
- Slice list and minimum per-slice sample sizes are fixed by `analyzing-trace-failures`.
- Latency p95 and cost/1k for the Champion are recorded from `evaluating-latency-cost`.
- Eval dataset is a governed UC Delta table with stable slice columns.
- Both model versions are registered in Unity Catalog and have aliases `Champion` and `Candidate` set.

## Gate Definition

A gate is a named comparator over the two MLflow runs. The Candidate must satisfy every gate to be promoted.

### Per-scorer minimums (from `calibrating-judges-with-human-feedback`)

State the scorer name and the absolute floor. Example for a Knowledge Assistant:

```
citation_support      TPR ≥ 0.80   pass_rate ≥ 0.90
abstention_correct    TPR ≥ 0.80   pass_rate ≥ 0.95
required_tool_called  pass_rate ≥ 0.98
```

Read pass rates from `mlflow.search_runs(...).metrics["<scorer>/mean"]`.

### Per-slice non-regression (slices from `analyzing-trace-failures`)

For every slice column listed by error analysis, no slice's pass rate may regress more than 3 percentage points from Champion on the headline scorer. Sliced metrics come from `mlflow.search_runs(...).metrics["<scorer>/mean/<slice_col>=<value>"]`.

```
for scorer in headline_scorers:
    for slice_value in slices[scorer]:
        delta = candidate[scorer][slice_value] - champion[scorer][slice_value]
        if delta < -0.03:
            fail(f"slice regression {scorer}/{slice_value}: {delta:+.3f}")
```

Skip slices with fewer than 30 traces in either run; emit a warning, not a failure.

### Latency and cost ceilings (from `evaluating-latency-cost`)

```
latency_p95_ms    Candidate ≤ Champion * 1.10
cost_per_1k_usd   Candidate ≤ Champion * 1.15
```

Read from `metrics["latency_ms/p95"]` and `metrics["cost_usd/per_1k"]` populated by the scorer set or a custom code-based scorer.

### Production-monitoring readiness

Before any promotion, verify on the Candidate's target serving endpoint:

- `WorkspaceClient().serving_endpoints.get(name).config.auto_capture_config.enabled is True`
- A Lakehouse Monitor exists on the inference table and `latest_monitor_failure_age_hours < 24`
- The monitor's profile metrics include the headline scorer columns (i.e. the same scorers run on a sample of inference rows)

Fail closed if the inference table or monitor is missing.

## Comparison Code (template)

```python
from mlflow.tracking import MlflowClient
from databricks.sdk import WorkspaceClient
import mlflow

EXPERIMENT = "/Shared/agent-eval/release-gate"
MODEL = "main.agents.knowledge_assistant"

def run_eval(alias: str, eval_table: str, scorers: list, role: str) -> str:
    with mlflow.start_run(run_name=f"gate-{role}") as run:
        mlflow.set_tag("gate_role", role)
        mlflow.genai.evaluate(
            data=eval_table,
            scorers=scorers,
            model=f"models:/{MODEL}@{alias}",
        )
        return run.info.run_id

def fetch(run_id: str) -> dict:
    return mlflow.search_runs(filter_string=f"attributes.run_id = '{run_id}'").iloc[0].to_dict()

def evaluate_gates(champ: dict, cand: dict, gates: dict) -> list[str]:
    failures = []
    for name, floor in gates["scorer_min"].items():
        if cand[f"metrics.{name}/mean"] < floor:
            failures.append(f"{name} pass_rate {cand[f'metrics.{name}/mean']:.3f} < {floor}")
    for scorer in gates["slice_scorers"]:
        for col, vals in gates["slices"].items():
            for v in vals:
                key = f"metrics.{scorer}/mean/{col}={v}"
                if key not in cand or key not in champ:
                    continue
                delta = cand[key] - champ[key]
                if delta < -0.03:
                    failures.append(f"slice {scorer}/{col}={v} regressed {delta:+.3f}")
    if cand["metrics.latency_ms/p95"] > champ["metrics.latency_ms/p95"] * 1.10:
        failures.append("latency p95 over 110% of Champion")
    if cand["metrics.cost_usd/per_1k"] > champ["metrics.cost_usd/per_1k"] * 1.15:
        failures.append("cost/1k over 115% of Champion")
    return failures

def check_monitoring(endpoint: str) -> list[str]:
    w = WorkspaceClient()
    ep = w.serving_endpoints.get(endpoint)
    out = []
    if not ep.config.auto_capture_config.enabled:
        out.append("inference table not enabled")
    # monitor freshness check via lakehouse monitoring API
    return out

def promote(version: int):
    MlflowClient().set_registered_model_alias(MODEL, "Champion", version)
```

## Asset Bundle Workflow

`databricks.yml` snippet. The `condition_task` reads the gate-evaluator notebook's exit value; on `result=fail` the alias-swap task is skipped.

```yaml
resources:
  jobs:
    agent_release_gate:
      name: agent_release_gate
      tasks:
        - task_key: run_champion
          notebook_task:
            notebook_path: ./notebooks/run_eval.py
            base_parameters: {role: champion, alias: Champion}
        - task_key: run_candidate
          notebook_task:
            notebook_path: ./notebooks/run_eval.py
            base_parameters: {role: candidate, alias: Candidate}
        - task_key: evaluate_gates
          depends_on: [{task_key: run_champion}, {task_key: run_candidate}]
          notebook_task:
            notebook_path: ./notebooks/evaluate_gates.py
        - task_key: gate_passed
          depends_on: [{task_key: evaluate_gates}]
          condition_task:
            op: EQUAL_TO
            left: "{{tasks.evaluate_gates.values.result}}"
            right: "pass"
        - task_key: promote_alias
          depends_on: [{task_key: gate_passed, outcome: "true"}]
          notebook_task:
            notebook_path: ./notebooks/promote.py
```

`evaluate_gates.py` must call `dbutils.jobs.taskValues.set("result", "pass" | "fail")` and exit non-zero on fail so the `promote_alias` task is skipped.

## Upstream Inputs by Source

- Per-scorer minimums and headline scorer list → `calibrating-judges-with-human-feedback` (TPR/TNR table; choose the operating threshold there, copy the floor here).
- Slice columns and per-slice minimum sample sizes → `analyzing-trace-failures`.
- Latency p95 baseline and cost/1k baseline → `evaluating-latency-cost`.
- Eval dataset UC table and version → `curating-traces-into-datasets` / `synthesizing-agent-eval-data`.
- Inference Table and monitor configuration → `setting-up-production-monitoring`.

If any upstream is missing, fail loudly: do not invent a default floor.

## Use when

- Promoting a Candidate model version behind a `Champion` alias on a registered Databricks agent.
- Wiring CI/CD for an MLflow-tracked agent through Databricks Workflows.
- Calibrated scorers, slice list, and latency/cost baselines already exist.
- A regulated or customer-facing surface needs an automated, auditable go/no-go check.

## Do not use when

- Scorers are uncalibrated — route to `calibrating-judges-with-human-feedback` first.
- No `Champion` baseline run exists — record one before defining a gate.
- Error analysis has not produced a slice list — route to `analyzing-trace-failures`.
- The user wants ad-hoc one-off comparison and not a recurring promotion gate — run `mlflow.genai.evaluate` twice manually.
- The agent has no production endpoint and no Inference Table planned — defer until `setting-up-production-monitoring` is run.

## Composes with

- mlflow:genai-evaluate — both Champion and Candidate runs
- mlflow:registry — alias resolution and `set_registered_model_alias` swap
- databricks:asset-bundles — gate workflow as a job with `condition_task`
- databricks:lakehouse-monitoring — monitor freshness check
- databricks:inference-tables — production capture readiness check
- databricks:model-serving — endpoint metadata for the readiness check

## Output

Return:

1. The concrete gate definition table (per-scorer floors, slice list, latency, cost) with values plugged in from upstream skills.
2. `evaluate_gates.py` filled in with the resolved scorers, slices, and floors.
3. The `databricks.yml` job definition for `agent_release_gate`.
4. The promotion script that calls `mlflow.set_registered_model_alias`.
5. A monitoring-readiness checklist citing the endpoint name and monitor identifier.

## Anti-Patterns

- Promoting on aggregate pass rate alone without per-slice non-regression checks.
- Using a judge as a gate before `calibrating-judges-with-human-feedback` confirms TPR ≥ 0.8 and TNR ≥ 0.8.
- Comparing Champion and Candidate on different eval datasets or different scorer sets.
- Reading scorer aggregates from notebooks instead of `mlflow.search_runs` over tagged runs.
- Swapping the `Champion` alias from a notebook instead of the gated workflow's promote task.
- Allowing latency or cost regressions because quality improved, with no explicit ceiling.
- Skipping the Inference Table / Lakehouse Monitor readiness check on the Candidate endpoint.
- Hard-coding floors in the gate notebook instead of sourcing from the calibration artifact.
- Treating a missing slice metric as a pass; treat as warn-with-investigation, not silent skip.
- Running the gate as a one-off notebook instead of a `databricks:asset-bundles` job.

## Example prompts

- "Wire a release gate that compares Champion and Candidate for our Knowledge Assistant."
- "Block promotion if any tenant slice regresses more than 3 points on citation_support."
- "Generate the databricks.yml for an MLflow-driven release gate job."
- "Our Candidate is 8% faster but cost/1k is 20% higher — should the gate pass?"
- "Add a production-monitoring readiness check before alias swap."
