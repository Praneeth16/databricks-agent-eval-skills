---
name: databricks-eval-audit
description: >
  Audits a Databricks AI agent eval pipeline across MLflow tracing, scorers,
  judge calibration, Review App, eval datasets, monitoring, and release
  gates, detects the agent surface, and routes to specialist skills. Use
  when inheriting an eval system, the surface or failure mode is unclear,
  starting from no infrastructure, or preparing a release. Do NOT use when
  the surface and failure mode are already classified and one specialist
  applies — invoke that specialist directly.
tier: meta
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:review-app
  - databricks:inference-tables
  - databricks:lakehouse-monitoring
databricks_artifacts:
  - mlflow.search_traces
  - mlflow.genai.evaluate
  - mlflow.genai.scorer
next_skills:
  - analyzing-trace-failures
  - debugging-rag-retrieval
  - writing-mlflow-judges
  - calibrating-judges-with-human-feedback
  - synthesizing-agent-eval-data
  - setting-up-production-monitoring
  - evaluating-supervisor-agent
  - evaluating-genie-spaces
  - defining-release-gates
---

# Databricks Eval Audit

Inspect a Databricks AI agent eval pipeline. Detect the agent surface, classify failures, and produce a prioritized findings report that routes to specialist skills.

## Overview

1. Detect the agent surface from the registered model or serving endpoint.
2. Gather eval artifacts: MLflow traces, scorers, judges, eval datasets, Review App assessments, Inference Tables, monitors, release gate jobs.
3. Run diagnostic checks across seven areas.
4. Produce a findings report ordered by impact.
5. Recommend at most four next specialist skills.

## Prerequisites

A Databricks workspace with at least one of:

- An MLflow experiment with traces (`mlflow.search_traces(experiment_ids=[...])`)
- A registered agent model (`databricks.agents.list_deployments()`)
- An Inference Table fed by a model serving endpoint
- A Genie space, Knowledge Assistant, custom agent, or Document Intelligence endpoint

If none exist, jump to "No Eval Infrastructure."

## Detect Agent Surface

Use these signals in order. Stop at the first that yields a definitive surface.

1. **Registered model flavor.** `mlflow.models.get_model_info(model_uri).flavors` — values such as `databricks-agent`, `langchain`, `openai`, `pyfunc`.
2. **Endpoint metadata.** `WorkspaceClient().serving_endpoints.get(name)` — `entity_name`, `entity_version`, foundation vs custom.
3. **Trace span pattern.** Span names in `mlflow.search_traces(...).trace.data.spans` — presence of `vector_search`, `genie_query`, `mcp_tool_call`, `uc_function`, `supervisor_route`, `parse_document`.
4. **User-declared.** Ask only if (1)–(3) yield no signal.

Map signals to surface:

- `vector_search` spans + retrieval prompts → RAG / Knowledge Assistant
- `genie_query` spans → Genie space
- `supervisor_route` plus nested agent calls → Supervisor Agent
- `mcp_tool_call` or `uc_function` spans without supervisor → tool-using custom agent
- `parse_document` or structured-output spans → Document Intelligence
- none of the above with `pyfunc` flavor → custom agent / `ResponsesAgent`

Record the detected surface in the report header.

## Diagnostic Checks

For each area: inspect actual artifacts. Record a finding only when the problem exists. Mark areas with no evidence as `Cannot determine — gather X`.

### 1. Error Analysis on Traces

**Check:** Has trace-grounded error analysis been done?

Look for: a UC Delta table of labeled traces, Review App assessments with category labels, notes referencing failure categories. Scorers without a labeled dataset means error analysis was skipped.

**Finding if missing:** Scorers built without trace-grounded analysis measure generic qualities. Route to `analyzing-trace-failures`. If no traces exist, route to `synthesizing-agent-eval-data` first.

**Check:** Were failure categories observed or borrowed?

Generic labels (`hallucination`, `toxicity`, `coherence`) suggest borrowing. Application-grounded labels (`missing claim_id parameter`, `wrong policy clause cited`, `ambiguous SQL grouping`) suggest observation.

**Finding if borrowed:** Borrowed categories miss surface-specific failures. Re-derive in `analyzing-trace-failures`.

### 2. Scorer and Judge Design

**Check:** Are scorers binary pass/fail?

Inspect `mlflow.genai.scorer` definitions. Flag any returning Likert scales, letter grades, or unbounded floats without a pass threshold.

**Finding if not binary:** Likert scales drift between annotators and judges. Convert to binary in `writing-mlflow-judges`.

**Check:** Does each judge target one failure mode?

Flag holistic judges (`rate overall response quality`).

**Finding if vague:** Holistic judges produce unactionable verdicts. One judge per failure mode with explicit pass/fail definitions and ≥3 few-shot examples per class. Use `writing-mlflow-judges`.

**Check:** Are code-based scorers used where possible?

Flag LLM judges used for: format validation, schema conformance, regex-checkable constraints, exact-match keyword presence, SQL correctness against ground truth.

**Finding if over-relying on judges:** Replace with pure-Python `mlflow.genai.scorer` returning `bool`. Reserve LLM judges for criteria requiring interpretation.

**Check:** Are similarity metrics used as primary scorers?

Flag ROUGE, BERTScore, cosine similarity, or embedding distance as the main metric for generated answers.

**Finding if present:** These measure surface overlap, not correctness. Replace with binary scorers grounded in observed failure modes.

### 3. Judge Calibration

**Check:** Are LLM judges validated against SME labels?

Look for a `calibrating-judges-with-human-feedback` artifact (TPR/TNR table, confusion matrix), Review App assessments compared to judge verdicts, alignment metrics in MLflow runs.

**Finding if unvalidated:** A judge in production with no validation may flag passing traces or miss failures. Route to `calibrating-judges-with-human-feedback`.

**Check:** Is alignment measured with TPR and TNR or with raw accuracy?

Flag `accuracy` or `agreement rate` as the headline metric.

**Finding if accuracy-based:** With class imbalance most traces pass; accuracy hides judge failures. Use TPR and TNR. Route to `calibrating-judges-with-human-feedback`.

**Check:** Is there a train / dev / test split?

Inspect whether few-shot examples in the judge prompt come from the same labeled set used to measure alignment.

**Finding if leaking:** Few-shot leakage inflates alignment. Split into train (few-shot), dev (iteration), test (final). Route to `calibrating-judges-with-human-feedback`.

### 4. Human Review

**Check:** Is the Review App configured?

Look for an active labeling session via `mlflow.genai.labeling.list_labeling_sessions()` and assessment writes in MLflow runs.

**Finding if missing:** No structured human review means no calibration source. Route to `setting-up-production-monitoring`.

**Check:** Who is labeling?

Determine whether domain experts (clinicians, underwriters, compliance officers, store managers) or generic annotators are labeling traces.

**Finding if outsourced without domain expertise:** Generic annotators miss domain failures. Enroll domain experts in the Review App.

**Check:** Are reviewers seeing full traces?

Flag review surfaces that show only the final assistant message.

**Finding if output-only:** Output-only review hides where the pipeline broke. Render input, retrieved context, tool calls, intermediate spans, and final output. Route to `setting-up-production-monitoring`.

### 5. Eval Datasets

**Check:** Are eval datasets stored as governed UC Delta tables?

Flag CSVs in DBFS, ad-hoc Pandas DataFrames in notebooks, or unversioned JSON files.

**Finding if ad-hoc:** Ad-hoc datasets cannot be versioned, lineage-tracked, or ACL'd. Promote to `<catalog>.<schema>.eval_dataset_v<n>`. Route to `synthesizing-agent-eval-data` for dataset construction.

**Check:** Is dataset size sufficient?

Targets: ≥100 traces for error-analysis saturation, ≥50 Pass and ≥50 Fail per judge for reliable TPR/TNR, ≥30 examples per slice for slice metrics.

**Finding if undersized:** Sparse datasets produce wide confidence intervals. Sample more traces using these strategies, in priority order:

- **Random** — always include alongside any other strategy to surface unknown issues.
- **Clustering** — group by embedding similarity over `mlflow.search_traces` outputs; review one per cluster.
- **Outliers** — high-latency, high-token, or high-tool-call-count traces.
- **Classifier-driven** — use an existing scorer or quick prompt classifier; mark for re-review.
- **Feedback-driven** — Inference Table rows with thumbs-down or guardrail flags.

If production traces are scarce, route to `synthesizing-agent-eval-data`.

**Check:** Are slices defined?

Look for slice columns: tenant, region, language, document type, tool used, surface.

**Finding if absent:** Aggregate metrics hide per-slice regressions. Add slice columns and report per-slice pass rates.

### 6. Production Monitoring

**Check:** Is `databricks:inference-tables` enabled on the serving endpoint?

`WorkspaceClient().serving_endpoints.get(name).config.auto_capture_config.enabled` should be true.

**Finding if disabled:** No production data, no failure-to-dataset loop. Enable Inference Tables on the endpoint.

**Check:** Is `databricks:lakehouse-monitoring` running on the inference table?

Flag missing monitor or stale monitor (last refresh older than 7 days).

**Finding if missing or stale:** Drift and quality regressions go undetected. Configure profile and drift monitors on the inference table. Route to `defining-release-gates` for monitor → gate wiring.

**Check:** Are scorers run on production traces, not only offline?

Look for a scheduled job that runs `mlflow.genai.evaluate` on a sample of inference table rows.

**Finding if offline-only:** Offline scores diverge from production over time. Schedule a sampled production scorer job in a Databricks Asset Bundle.

### 7. Pipeline Hygiene

**Check:** When was error analysis last run, relative to the last model or prompt change?

Compare the most recent labeled trace dataset update time with the model registry alias's last-promotion time.

**Finding if stale:** Failure modes shift after changes. Re-run after each model swap, prompt rewrite, or tool addition. Route to `analyzing-trace-failures`.

**Check:** Are release gates wired to MLflow runs?

Look for a Databricks Workflows task that compares `Champion` vs `Candidate` model alias evaluation runs and gates promotion.

**Finding if absent:** Promotion is vibes-based. Define gates in `defining-release-gates`.

## No Eval Infrastructure

If the user has no traces, scorers, or labeled data:

1. Enable MLflow autologging and re-run the agent on representative inputs to populate traces.
2. Run `analyzing-trace-failures` on the resulting traces.
3. If no representative inputs exist, route to `synthesizing-agent-eval-data`, then loop to step 1.
4. Do not recommend judges, monitors, or release gates before error analysis completes.

## Use when

- Inheriting an existing Databricks agent eval pipeline.
- Surface or failure mode is ambiguous.
- Preparing a release on an agent without documented evals.
- The user asks how to evaluate something without naming the surface.
- The user asks how this repo composes with upstream MLflow or Databricks skills.

## Do not use when

- The surface and failure mode are already known and a single specialist applies — invoke that specialist directly.
- The user only wants platform implementation details — defer to upstream `databricks:*` skills.
- The user only wants MLflow API code — defer to upstream `mlflow:*` skills.

## Composes with

- mlflow:tracing — `mlflow.search_traces` and span schema
- mlflow:genai-evaluate — `mlflow.genai.evaluate` execution
- mlflow:scorers — scorer registration and built-in metrics
- databricks:agents-deploy — endpoint and model-registry inspection
- databricks:review-app — Review App configuration
- databricks:inference-tables — production trace logging
- databricks:lakehouse-monitoring — monitor configuration

## Output

Header:

```
Surface: <detected>
Critical findings: <count>
```

Then findings, ordered by impact:

```
### <Problem title>
Status: <Problem exists | OK | Cannot determine>
Evidence: <artifact path | metric | quote>
Fix: <concrete action> → <next-skill>
```

Group findings under the seven areas. Omit areas with no problems.

End with:

```
Recommended next skills:
1. <skill-name> — <one-line reason>
2. ...
```

Cap recommendations at four. More than four means the audit was not focused enough.

## Anti-Patterns

- Running the audit as a checklist without inspecting MLflow artifacts.
- Recommending judges or monitors before error analysis is complete.
- Routing to more than four specialist skills in one audit.
- Suggesting LLM judges for failures a code-based scorer can handle.
- Recommending CSV eval datasets when UC Delta tables are available.
- Assuming every Databricks agent is RAG.
- Treating the audit as one-time; re-audit after model swap, prompt rewrite, or tool change.

## Example prompts

- "How should I evaluate our Agent Bricks supervisor workflow?"
- "We have MLflow traces and SME feedback but no release gate."
- "Our Knowledge Assistant gives cited answers but users still say they are wrong."
- "Audit our eval pipeline before next week's release."
- "We are starting from scratch — no traces, no judges. Where do we begin?"
