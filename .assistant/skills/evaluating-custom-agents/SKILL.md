---
name: evaluating-custom-agents
description: >
  Evaluates Databricks custom agents — `ResponsesAgent`, framework-wrapped
  (LangChain, LlamaIndex, AutoGen), and bespoke `pyfunc`. Verifies trace
  contract, runs `mlflow.genai.evaluate` on the deployed endpoint,
  classifies failures, and routes to lifecycle skills. Use when the
  surface is a custom agent and the failure class is not yet pinned. Do
  NOT use when the agent is Knowledge Assistant, Genie, Supervisor, or
  Document Intelligence — invoke that surface skill instead.
tier: surface
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - mlflow:registry
  - databricks:agents-deploy
  - databricks:model-serving
  - databricks:unity-catalog
  - databricks:inference-tables
databricks_artifacts:
  - mlflow.pyfunc.log_model
  - mlflow.langchain.log_model
  - databricks.agents.deploy
  - mlflow.start_span
  - mlflow.genai.evaluate
  - mlflow.genai.scorer
next_skills:
  - analyzing-trace-failures
  - evaluating-tool-calling
  - writing-mlflow-judges
  - defining-release-gates
---

# Evaluating Custom Agents

Drive the evaluation lifecycle for a custom-deployed Databricks agent: confirm the trace contract, run a baseline `mlflow.genai.evaluate`, classify failures, and route to the right lifecycle skill. This skill does not write judges, debug retrieval, or set release gates — it dispatches.

## Overview

1. Detect the framework variant from the registered model and serving endpoint.
2. Verify the stable trace contract; missing span types are first-class findings.
3. Run the pre-deploy checklist; block evaluation if any item fails.
4. Execute a baseline `mlflow.genai.evaluate` over the eval dataset UC table.
5. Classify failures and route to ≤4 lifecycle skills via the decision tree.
6. Emit the output template.

## Prerequisites

- A registered model logged with `mlflow.pyfunc.log_model`, `mlflow.langchain.log_model`, or another MLflow flavor, deployed via `databricks.agents.deploy(model_name, model_version, ...)`.
- An eval dataset stored as a UC Delta table: `<catalog>.<schema>.eval_dataset_v<n>`.
- MLflow tracing enabled in the agent's `predict` path (`mlflow.start_span(name=..., span_type=...)` calls or framework auto-instrumentation).
- The endpoint reachable from the workspace running `mlflow.genai.evaluate`.

If any prerequisite is missing, fail loudly and route to the corresponding upstream skill (`mlflow:tracing`, `databricks:agents-deploy`, `databricks:unity-catalog`).

## Detect Framework Variant

Use these signals in order; stop at the first definitive answer.

1. `mlflow.models.get_model_info(model_uri).flavors` — `langchain`, `llama_index`, `pyfunc`, `transformers`.
2. `WorkspaceClient().serving_endpoints.get(name).config` — entity name, environment vars indicating framework.
3. Span-name pattern in `mlflow.search_traces(...).trace.data.spans` — `ChatOpenAI`, `LlamaIndexQueryEngine`, `AutoGenGroupChat`, or only generic `predict` spans.

Map to variant:

- `langchain` flavor or `langchain_*` spans → LangChain-wrapped agent.
- `llama_index` flavor or `LlamaIndex*` spans → LlamaIndex agent.
- `pyfunc` flavor with `ResponsesAgent`-style request schema (`{"input": [{"role":..., "content":...}]}`) → `databricks-agents` SDK `ResponsesAgent`.
- `pyfunc` flavor without `ResponsesAgent` schema → bespoke pyfunc agent.

Record the variant in the report header.

## Stable Trace Contract

Every custom agent must emit these span types. Missing span types are findings, not warnings.

| Span | `span_type` | Required when | Findings if missing |
|------|-------------|----------------|---------------------|
| Input | `CHAIN` or `AGENT` (root) | always | Trace cannot be replayed; route to `mlflow:tracing`. |
| Retrieval | `RETRIEVER` | agent reads any vector index, UC table, or document store | Cannot evaluate retrieval; route to `debugging-rag-retrieval` and `evaluating-vector-search-quality`. |
| Tool call | `TOOL` (one per call) | agent invokes any tool, MCP server, or UC function | Cannot evaluate tool-calling; route to `evaluating-tool-calling`. |
| Final answer | `LLM` or `CHAIN` (leaf) | always | Cannot score outputs; route to `mlflow:tracing`. |

Verify with:

```python
import mlflow

findings: list[tuple[str, str]] = []
traces = mlflow.search_traces(experiment_ids=[exp_id], max_results=20)
for t in traces.itertuples():
    types = {s.span_type for s in t.trace.data.spans}
    if "RETRIEVER" not in types and agent_uses_retrieval:
        findings.append(("missing RETRIEVER span", t.trace.info.request_id))

for msg, request_id in findings:
    print(f"FINDING: {msg} request_id={request_id}")
```

For `ResponsesAgent`, also confirm a root span with `inputs` matching the `ResponsesAgent` request schema (`input` list of role/content objects).

## Pre-Deploy Checklist

Block evaluation until every item is true. Each failure routes to a fix.

- [ ] **Tracing on.** `mlflow.start_span` or framework auto-instrumentation produces all required span types on a sample run. Fix: enable in `predict`; route to `mlflow:tracing`.
- [ ] **Schema match.** Endpoint request and response match the registered model signature; for `ResponsesAgent`, the request matches the SDK schema. Fix: re-log with `signature=`.
- [ ] **Eval dataset ready.** UC Delta table `<catalog>.<schema>.eval_dataset_v<n>` exists with ≥100 rows, slice columns populated, and `expected_*` ground-truth columns present. Fix: route to `synthesizing-agent-eval-data` or `curating-traces-into-datasets`.
- [ ] **Scorers calibrated.** Every LLM judge in the scorer list has TPR ≥ 0.8 and TNR ≥ 0.8 on a held-out test split. Fix: route to `calibrating-judges-with-human-feedback`.
- [ ] **Latency baseline measured.** Champion p50, p95, and per-1k-token cost recorded as a labeled MLflow run. Fix: route to `evaluating-latency-cost`.

## Baseline Evaluation

Run once after the checklist passes:

```python
import mlflow
from databricks.sdk import WorkspaceClient

ws = WorkspaceClient()
endpoint = "agents_<catalog>_<schema>_<name>"

def predict_fn(req):
    return ws.serving_endpoints.query(name=endpoint, inputs=req).predictions

with mlflow.start_run(run_name=f"baseline_{model_version}"):
    result = mlflow.genai.evaluate(
        model=lambda req: predict_fn(req),
        data="<catalog>.<schema>.eval_dataset_v1",
        scorers=[
            # code-based and calibrated LLM scorers, registered separately
        ],
    )
```

Read per-trace verdicts from `runs:/<run_id>/eval/results` and per-slice aggregates from the metrics dict.

## Failure Classification → Decision Tree

Inspect the eval results and trace evidence. For each failing slice, route by **dominant** failure class.

| Failure class | Signal | Next skill |
|---------------|--------|------------|
| Correctness on final answer | judge `Fail` on outputs that have all needed inputs and clean spans | `writing-mlflow-judges` (refine or add per-failure-mode judge), `analyzing-trace-failures` if categories unclear |
| Tool selection / arguments | wrong `TOOL` span chosen, malformed args, missing required tool call | `evaluating-tool-calling`; if MCP server is the source, `auditing-mcp-tooling`; if UC function, `auditing-uc-function-tools` |
| Retrieval insufficient or off-topic | `RETRIEVER` span returns wrong chunks, low recall@k, or empty | `evaluating-vector-search-quality`, then `debugging-rag-retrieval` |
| Multi-turn breakdown | failures only on turn ≥2; coherence, state, or memory issues | `analyzing-conversation-failures` |
| Latency / cost regression | p95 or cost-per-1k crosses threshold; quality unchanged | `evaluating-latency-cost` |
| Trace contract violation | missing required span type from the contract table | `mlflow:tracing` (upstream); do not proceed until fixed |
| Release readiness | quality, latency, cost all measured; no gate wired | `defining-release-gates` and `setting-up-production-monitoring` |

Cap routing at four skills. If more than four classes dominate, the eval dataset is too broad — split it and re-run.

## Use when

- The agent is a custom-deployed Databricks agent (`ResponsesAgent`, framework-wrapped, or bespoke `pyfunc`).
- The user needs an evaluation plan, baseline run, or failure-class routing.
- Surface is known to be custom; failure class is not yet pinned.

## Do not use when

- The surface is Knowledge Assistant — use `evaluating-knowledge-assistant`.
- The surface is Genie — use `evaluating-genie-spaces`.
- The surface is a Supervisor / multi-agent orchestrator — use `evaluating-supervisor-agent`.
- The surface is Document Intelligence / IDP — use `evaluating-document-intelligence`.
- The failure class is already known — invoke the lifecycle skill directly.
- The user wants raw platform mechanics — defer to `databricks:agents-deploy`, `databricks:model-serving`, or `mlflow:*`.

## Composes with

- mlflow:tracing — `mlflow.start_span` and span-type contract
- mlflow:genai-evaluate — baseline `mlflow.genai.evaluate` execution
- mlflow:scorers — scorer registration and `Feedback` entities
- mlflow:registry — model version, alias, and signature lookup
- databricks:agents-deploy — `databricks.agents.deploy(model_name, model_version, ...)` and endpoint registration
- databricks:model-serving — endpoint query and config inspection
- databricks:unity-catalog — eval dataset table governance
- databricks:inference-tables — production trace capture for the failure-to-dataset loop

## Output

```
Surface: custom agent (<framework>)
Model: <catalog>.<schema>.<name> v<version>
Endpoint: <endpoint_name>
Trace contract: <complete | missing: span_types>
Pre-deploy checklist: <pass | failing: items>
Baseline run: runs:/<run_id>

Findings ordered by impact:
1. <Failure class> — <one-line evidence> → <next-skill>
2. ...

Next skills (≤4):
1. <skill-name> — <one-line reason>
2. ...
```

## Anti-Patterns

- Scoring final answers without inspecting tool, retrieval, and intermediate spans.
- Treating a missing `RETRIEVER` or `TOOL` span as a warning instead of a finding.
- Running `mlflow.genai.evaluate` against the registered model object instead of the deployed endpoint when latency or cost is in scope.
- Using mocked traces; the agent must execute under `mlflow.start_span` instrumentation.
- Aggregating pass-rate without slice columns, hiding per-tenant or per-language regressions.
- Promoting a candidate before scorers reach TPR ≥ 0.8 and TNR ≥ 0.8.
- Routing to more than four lifecycle skills from one eval pass.
- Recommending Knowledge Assistant, Genie, or Supervisor procedures for a custom agent.
- Re-deriving platform mechanics already covered by `databricks:agents-deploy` or `mlflow:tracing`.

## Example prompts

- "Evaluate our LangChain-wrapped agent deployed via `databricks.agents.deploy`."
- "Our `ResponsesAgent` is slow on multi-turn — where do we start?"
- "Set a baseline `mlflow.genai.evaluate` for our pyfunc tool-using agent."
- "We changed the system prompt on the custom agent; what regression run should we make?"
- "Our custom agent traces are missing tool spans — how do we proceed?"
