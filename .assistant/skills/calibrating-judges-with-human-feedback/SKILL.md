---
name: calibrating-judges-with-human-feedback
description: >
  Calibrates an MLflow judge against Review App SME labels, reports TPR/TNR
  on a held-out test split, applies the Rogan-Gladen bias correction, and
  logs alignment metrics to the MLflow run. Use when a judge from
  `writing-mlflow-judges` exists and ≥50 Pass + ≥50 Fail SME labels sit in
  the test split. Do NOT use when the scorer is code-based, when no judge
  has been written, or when fewer than 50 labels per class are available.
tier: lifecycle
composes_with:
  - mlflow:genai-evaluate
  - mlflow:scorers
  - mlflow:tracing
  - databricks:review-app
  - databricks:unity-catalog
  - databricks:agents-deploy
databricks_artifacts:
  - mlflow.genai.evaluate
  - mlflow.entities.Feedback
  - mlflow.log_metrics
next_skills:
  - defining-release-gates
  - setting-up-production-monitoring
  - writing-mlflow-judges
---

# Calibrating Judges With Human Feedback

Validate an `mlflow.genai.scorer` LLM judge against SME labels. Report TPR, TNR, and a Rogan-Gladen-corrected production failure rate. Gate downstream release-gate use on TPR ≥ 0.8 AND TNR ≥ 0.8.

## Overview

1. Confirm the judge under test was produced by `writing-mlflow-judges` and the train / dev / test split contract is intact.
2. Materialize the test split from `<catalog>.<schema>.judge_labels__<name>` filtered to `split = 'test'` (≥50 Pass + ≥50 Fail).
3. Run `mlflow.genai.evaluate(data=test_split, scorers=[judge], model=None)` to score every labeled trace.
4. Build the confusion matrix, compute TPR and TNR, and inspect every disagreement.
5. If TPR < 0.8 or TNR < 0.8, iterate on the judge prompt against the **dev** split only, then return to step 3 with a fresh test pass.
6. Apply the Rogan-Gladen correction to convert the raw production pass-rate into a corrected estimate; report the bootstrap 95% CI.
7. Write TPR, TNR, corrected rate, and CI back to the judge's MLflow run via `mlflow.log_metrics` and emit a handoff note for `defining-release-gates`.

## Prerequisites

- The judge exists as a registered `mlflow.genai.scorer` from `writing-mlflow-judges`.
- A UC Delta table `<catalog>.<schema>.judge_labels__<name>` exists with columns: `trace_id`, `inputs` (struct), `outputs` (struct), `retrieved_context` (array<struct>), `human_label` ('Pass' | 'Fail'), `split` ('train' | 'dev' | 'test'), `labeled_by`, `labeled_at`.
- The `test` partition has ≥50 Pass and ≥50 Fail rows. The `train` partition supplied few-shots to the judge prompt and is **off-limits** here.
- Labels were produced by domain experts (clinicians, underwriters, compliance officers, store managers — not generic crowd workers).

## Producing The Labeled Split With The Review App

Use `databricks:review-app` to collect labels, then materialize the UC table.

```python
from databricks.agents import review_app
import mlflow

app = review_app.get_review_app()
session = app.create_labeling_session(
    name=f"calibrate__{judge_name}",
    agent=registered_model_uri,
    assigned_users=["sme1@company.com", "sme2@company.com"],
    label_schemas=[
        review_app.label_schemas.LabelSchema(
            name="human_label",
            type="feedback",
            title=f"Does this trace PASS or FAIL the {judge_name} criterion?",
            input=review_app.label_schemas.InputCategorical(options=["Pass", "Fail"]),
            instruction=judge_pass_fail_definitions,  # verbatim from writing-mlflow-judges
        )
    ],
)
session.add_traces(mlflow.search_traces(experiment_ids=[exp_id], max_results=300))
```

After SMEs label, write assessments into the UC table and stamp the split column. Use stratified sampling to guarantee ≥50 Pass and ≥50 Fail in `split = 'test'`:

```python
from pyspark.sql.functions import col, lit, row_number
from pyspark.sql.window import Window

assessments = spark.read.format("mlflow-assessments").load(session.url)
labeled = (
    assessments
    .filter(col("schema_name") == "human_label")
    .selectExpr("trace_id", "value as human_label", "user as labeled_by", "create_time as labeled_at")
    .join(traces_with_io, "trace_id")
)

# Stratified split: 15% train, 40% dev, 45% test, balanced per class.
from pyspark.sql.functions import row_number, expr, count
from pyspark.sql.window import Window

w = Window.partitionBy("human_label").orderBy("trace_id")
ranked = labeled.withColumn("rn", row_number().over(w))
class_counts = labeled.groupBy("human_label").agg(count("*").alias("n"))
ranked_with_n = ranked.join(class_counts, "human_label")
split_df = ranked_with_n.withColumn(
    "split",
    expr(
        "CASE WHEN rn <= 0.15 * n THEN 'train' "
        "WHEN rn <= 0.55 * n THEN 'dev' ELSE 'test' END"
    ),
)
split_df.write.mode("overwrite").saveAsTable(f"{catalog}.{schema}.judge_labels__{judge_name}")
```

The split column is the canonical contract with `writing-mlflow-judges`: train rows feed few-shot examples in the judge prompt, dev rows drive iteration, test rows are unseen until step 3.

## Running The Judge On The Test Split

```python
import mlflow

test = spark.table(f"{catalog}.{schema}.judge_labels__{judge_name}").filter("split = 'test'").toPandas()

with mlflow.start_run(run_name=f"calibrate__{judge_name}") as run:
    result = mlflow.genai.evaluate(
        data=test,                    # contains inputs, outputs, retrieved_context
        scorers=[judge_under_test],   # the @scorer from writing-mlflow-judges
        model=None,                   # rows already carry outputs; do not re-run the agent
    )
    eval_run_id = run.info.run_id

scored = result.tables["eval_results_table"]  # judge verdict per row
```

Do **not** pass the agent in `model=` — outputs are already labeled. Re-running the agent breaks the alignment between SME label and judge verdict.

## Confusion Matrix And TPR / TNR

Compute on the test split only. Use Pass as the positive class.

```python
import numpy as np

human = test["human_label"].values            # 'Pass' | 'Fail'
judge = scored[f"{judge_name}/value"].values  # bool

tp = int(((human == "Pass") & (judge == True)).sum())
fn = int(((human == "Pass") & (judge == False)).sum())
tn = int(((human == "Fail") & (judge == False)).sum())
fp = int(((human == "Fail") & (judge == True)).sum())

tpr = tp / (tp + fn)   # Pass-recall: when SME says Pass, judge agrees
tnr = tn / (tn + fp)   # Fail-recall: when SME says Fail, judge agrees
```

Report exactly this confusion-matrix table:

|             | Judge Pass | Judge Fail |
|-------------|------------|------------|
| **SME Pass** | TP = `<n>` | FN = `<n>` |
| **SME Fail** | FP = `<n>` | TN = `<n>` |

Report TPR and TNR. Do **not** report raw accuracy — class imbalance hides judge failures.

## Disagreement Triage

For every row in `{(SME=Pass, judge=Fail)} ∪ {(SME=Fail, judge=Pass)}`, classify the cause:

| Row class | Pattern | Fix |
|-----------|---------|-----|
| False Fail (SME Pass, judge Fail) | Judge too strict; rejects valid paraphrase or borderline-good answer | Tighten Pass definition; add a borderline-Pass few-shot from the **train** split |
| False Pass (SME Fail, judge Pass) | Judge too lenient; misses subtle hallucination or wrong-clause citation | Tighten Fail definition; add a borderline-Fail few-shot from the **train** split |
| Label noise | Two SMEs would label this differently | Re-label with a second SME; if still ambiguous, drop from the set and document the gap |
| Out-of-scope | Trace exercises a failure mode the judge was not designed for | Out of scope for this judge; route to a separate failure-mode-specific judge |

Iterate on the **dev** split, never on the test split. After every prompt change, re-score dev and only re-touch test once dev TPR and TNR exceed the threshold by ≥3 points (margin for test-set variance).

## Acceptance Thresholds

| Metric | Minimum to gate releases | Target |
|--------|--------------------------|--------|
| TPR    | ≥ 0.80                   | ≥ 0.90 |
| TNR    | ≥ 0.80                   | ≥ 0.90 |

A judge that does not clear 0.80 on either axis is **not** allowed to feed `defining-release-gates`. Do one of:

- Iterate the prompt on dev and re-test once.
- Swap to a more capable judge endpoint (e.g., `databricks-claude-3-7-sonnet` if currently on a smaller model).
- Decompose the criterion into sub-judges, each calibrated separately.
- Re-examine SME labels — if SMEs disagree with each other, the rubric is ambiguous and `writing-mlflow-judges` must be re-entered.

## Bias-Corrected Production Failure Rate

Raw judge pass-rate on unlabeled production traces is biased by the judge's TPR and TNR. Apply the Rogan-Gladen correction:

```
theta_hat = (p_obs + TNR - 1) / (TPR + TNR - 1)
```

- `p_obs` — fraction of unlabeled production traces the judge scored Pass
- `TPR`, `TNR` — measured on the test split
- `theta_hat` — corrected estimate of true production pass-rate; clip to `[0, 1]`

The corrected production **failure** rate is `1 - theta_hat`. The denominator collapses when `TPR + TNR ≈ 1` (judge no better than coin flip); refuse to report a corrected rate in that regime.

```python
def rogan_gladen(p_obs: float, tpr: float, tnr: float) -> float:
    denom = tpr + tnr - 1
    if abs(denom) < 0.05:
        raise ValueError("judge alignment too weak for bias correction")
    return float(np.clip((p_obs + tnr - 1) / denom, 0.0, 1.0))
```

### Bootstrap 95% CI

A point estimate is insufficient. Resample the test split 2,000 times with replacement, recompute TPR/TNR/theta_hat, and take the 2.5th and 97.5th percentiles.

```python
def bootstrap_ci(human, judge, p_obs, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    estimates = []
    idx_all = np.arange(len(human))
    for _ in range(n):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        h, j = human[idx], judge[idx]
        tp_b = int(((h == "Pass") & (j == True)).sum())
        fn_b = int(((h == "Pass") & (j == False)).sum())
        tn_b = int(((h == "Fail") & (j == False)).sum())
        fp_b = int(((h == "Fail") & (j == True)).sum())
        if tp_b + fn_b == 0 or tn_b + fp_b == 0:
            continue
        tpr_b = tp_b / (tp_b + fn_b)
        tnr_b = tn_b / (tn_b + fp_b)
        denom = tpr_b + tnr_b - 1
        if abs(denom) < 0.05:
            continue
        estimates.append(np.clip((p_obs + tnr_b - 1) / denom, 0.0, 1.0))
    return float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))
```

If the CI half-width exceeds 0.10, the test split is too small — collect more SME labels before trusting the corrected rate.

## Logging Alignment Metrics To MLflow

Write every metric back to the calibration run so `defining-release-gates` can read them:

```python
mlflow.update_run(
    run_id=eval_run_id,
    status="FINISHED",
)
with mlflow.start_run(run_id=eval_run_id):
    mlflow.log_metric(f"{judge_name}/tpr", tpr)
    mlflow.log_metric(f"{judge_name}/tnr", tnr)
    mlflow.log_metric(f"{judge_name}/test_n_pass", tp + fn)
    mlflow.log_metric(f"{judge_name}/test_n_fail", tn + fp)
    mlflow.log_metric(f"{judge_name}/corrected_pass_rate", theta_hat)
    mlflow.log_metric(f"{judge_name}/corrected_ci_lo", ci_lo)
    mlflow.log_metric(f"{judge_name}/corrected_ci_hi", ci_hi)
    mlflow.set_tag(f"{judge_name}/calibration_table",
                   f"{catalog}.{schema}.judge_labels__{judge_name}")
    mlflow.set_tag(f"{judge_name}/gate_eligible", str(tpr >= 0.8 and tnr >= 0.8))
```

The `gate_eligible` tag is the contract `defining-release-gates` checks before wiring the judge into a Champion-vs-Candidate gate.

## Re-Calibration Triggers

Re-run this skill end-to-end whenever any of the following changes:

- Judge prompt edited (any line)
- Judge model endpoint swapped or version pinned to a new revision
- Agent under evaluation upgraded (new model, new tools, new prompt)
- Production CI half-width exceeds 0.10 for two consecutive monitoring windows
- A new failure-mode slice (tenant, language, document type) emerges in production traces

## Use when

- A judge from `writing-mlflow-judges` exists and has not been calibrated.
- ≥50 Pass and ≥50 Fail SME labels are available in `split = 'test'`.
- A release gate or production monitor will consume this judge's verdicts.
- The agent or judge has changed and a previously calibrated judge needs re-validation.

## Do not use when

- The scorer is code-based and deterministic — calibration adds no signal.
- No judge has been written yet — run `writing-mlflow-judges` first.
- The failure mode has not been named from real traces — run `analyzing-trace-failures` first.
- Fewer than 50 Pass or 50 Fail labels exist — collect more via the Review App first.
- Labels come from generic crowd workers, not domain experts — relabel with SMEs.

## Composes with

- mlflow:genai-evaluate — `mlflow.genai.evaluate` execution on the labeled test split
- mlflow:scorers — the `@scorer` under calibration and its `Feedback` outputs
- mlflow:tracing — `mlflow.search_traces` for sourcing traces into the Review App
- databricks:review-app — labeling sessions, label schemas, SME assignment
- databricks:unity-catalog — `<catalog>.<schema>.judge_labels__<name>` Delta table
- databricks:agents-deploy — judge endpoint resolution

## Output

Return:

1. The confusion-matrix table (TP / FN / FP / TN counts).
2. TPR, TNR, n_pass, n_fail on the test split.
3. The Rogan-Gladen corrected production pass-rate with bootstrap 95% CI, or an explicit refusal if `TPR + TNR - 1 < 0.05`.
4. A disagreement-triage list: every false-Pass and false-Fail with a one-line cause and proposed fix.
5. The MLflow run ID with logged metrics and the `gate_eligible` tag.
6. A handoff note: if `gate_eligible = True`, route to `defining-release-gates`; else route back to `writing-mlflow-judges` with the dev-split disagreement list.

## Anti-Patterns

- Reporting raw accuracy or percent agreement instead of TPR and TNR
- Iterating the judge prompt against the test split (test-set leakage inflates alignment)
- Drawing few-shot examples from dev or test rows already used for measurement
- Calibrating on fewer than 50 Pass or 50 Fail labels
- Calibrating on labels from generic annotators when the domain requires SMEs
- Re-running the agent during calibration (`model=agent`) instead of scoring stored outputs
- Reporting a corrected production rate when `TPR + TNR - 1 < 0.05`
- Reporting a point estimate without a bootstrap confidence interval
- Promoting a judge with TPR < 0.8 or TNR < 0.8 into a release gate
- Skipping re-calibration after a judge prompt edit, model swap, or agent upgrade
- Treating "Cannot determine" judge verdicts as Fail in the confusion matrix instead of excluding or labeling abstain
- Using a single broad judge to cover multiple failure modes in one calibration run

## Example prompts

- "Calibrate our citation-support judge against the SME labels in `main.eval.judge_labels__citation_support`."
- "Our judge is in production but we have no TPR/TNR — run a calibration and tell me if it can gate releases."
- "We swapped the judge endpoint to Claude 3.7 Sonnet — re-validate alignment before the next release."
- "SMEs disagree with the judge on borderline cases — show me the false-Pass and false-Fail rows."
- "Compute the Rogan-Gladen-corrected failure rate on last week's production traces with this judge."
