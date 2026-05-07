---
name: evaluating-supervisor-agent
description: >
  Evaluates a Databricks Supervisor Agent that routes to sub-agents
  (Knowledge Assistants, Genie, agent endpoints, MCP, UC functions);
  emits route, delegation, synthesis, loop, and cost
  `mlflow.genai.scorer` callables plus a 3-tier per-route release gate.
  Use when traces have `supervisor_route` spans over sub-agent spans and
  a route x scenario sample exists. Do NOT use when the agent is
  single-agent (use `evaluating-custom-agents`) or the issue is tool
  runtime (use `evaluating-tool-calling`).
tier: surface
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:unity-catalog
  - databricks:asset-bundles
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - mlflow.genai.evaluate
  - <catalog>.<schema>.supervisor_route_eval_v<n>
  - <catalog>.<schema>.supervisor_route_metrics
next_skills:
  - evaluating-tool-calling
  - writing-mlflow-judges
  - evaluating-latency-cost
  - defining-release-gates
---

# Evaluating Supervisor Agent

Produce a registered set of `mlflow.genai.scorer` callables that score a Databricks Supervisor Agent across five dimensions, plus a 3-tier release gate that blocks promotion on per-route precision, synthesis judge alignment, latency p95, and cost p95.

## Overview

1. Confirm the trace surface: `supervisor_route` span at the top, sub-agent spans nested inside, optional `loop_count` attribute.
2. Build the route x scenario gold table (`expected_route` per query) in Unity Catalog.
3. Register five scorers: `selected_correct_route`, `delegation_payload_complete`, `synthesis_grounded_in_subagent_outputs`, `route_loop_count_under_threshold`, `subagent_cost_within_budget`.
4. Run `mlflow.genai.evaluate` against the gold table and a labeled-trace dataset; write per-route precision and synthesis TPR/TNR to `<catalog>.<schema>.supervisor_route_metrics`.
5. Wire the release gate: per-route precision, synthesis TPR/TNR, latency p95, cost p95.

## Prerequisites

- MLflow tracing emits a `supervisor_route` span with attributes `selected_route`, `available_routes`, optionally `confidence`. Sub-agent spans (Knowledge Assistant, Genie, agent endpoint, MCP tool, UC function) are nested inside it.
- A fixed list of routes (sub-agents) the supervisor can pick from.
- A labeled trace set sized to ≥30 examples per route, ≥30 multi-route examples, ≥30 no-route (clarify or refuse) examples.
- `evaluating-tool-calling` has been run if any sub-agent is a tool-using agent — supervisor scoring assumes sub-agent runtime correctness is already gated.

## Trace Schema the Scorers Read

```
trace.data.spans
├─ supervisor_route          attrs: selected_route, available_routes, confidence?, loop_count?
│   ├─ knowledge_assistant   (sub-agent span)
│   ├─ genie_query           (sub-agent span)
│   ├─ agent_endpoint_call   (sub-agent span)
│   ├─ mcp_tool_call         (sub-agent span)
│   └─ uc_function           (sub-agent span)
└─ synthesis                 final answer span (reads sub-agent outputs)
```

Required attribute reads:

- `selected_route: str` — the route the supervisor committed to.
- `available_routes: list[str]` — the menu the supervisor saw at decision time.
- `confidence: float` — optional; record if present.
- `loop_count: int` — optional; depth of supervisor → sub-agent → supervisor cycles in the trace.
- Sub-agent span `outputs` — the structured result the supervisor consumed.
- Sub-agent span `usage.total_tokens` and `usage.cost_usd` — for cost discipline.

If `available_routes` is missing, fail loudly. The scorer cannot distinguish "wrong choice" from "route not offered."

## Sample-Routing-Table Generation

Build a route x scenario grid as the gold eval set. Persist to `<catalog>.<schema>.supervisor_route_eval_v<n>` with columns:

```
request_id STRING
query STRING
expected_route STRING            -- one of available_routes, or "clarify", or "refuse"
expected_subtask STRING          -- the sub-task the supervisor should pass to the sub-agent
scenario STRING                  -- e.g. "single_route", "multi_route", "ambiguous", "out_of_scope"
difficulty STRING                -- "easy", "borderline", "hard"
slice STRING                     -- tenant, region, language, etc.
expected_synthesis_facts ARRAY<STRING>  -- ground-truth facts the final answer must contain
```

Grid construction rules:

- For each route R, produce ≥10 single-route queries (only R is correct), ≥5 borderline queries (R vs adjacent route), ≥5 negative queries (R must NOT be picked).
- ≥10 multi-route queries that require fan-out + synthesis across ≥2 routes.
- ≥10 ambiguous queries with `expected_route = "clarify"`.
- ≥10 out-of-scope queries with `expected_route = "refuse"`.
- Generate borderline cases via `synthesizing-agent-eval-data` using the per-route description as the persona; never reuse training few-shots in this table.

## Eval Dimensions

1. **Routing precision** — for each route R, fraction of traces where `selected_route == R` and `expected_route == R`, conditional on `selected_route == R`.
2. **Delegation quality** — sub-agent received the right sub-task and the right minimum context (no over-passing of full conversation, no missing entity).
3. **Synthesis quality** — final answer reflects sub-agent outputs faithfully; no fact added or dropped.
4. **Loop containment** — `loop_count ≤ max_depth` (default 3); no infinite ping-pong between two sub-agents.
5. **Cost discipline** — sum of sub-agent `usage.cost_usd` per request ≤ per-route budget.

## Required Scorers

### 1. `selected_correct_route` (code-based)

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

@scorer
def selected_correct_route(inputs: dict, trace) -> Feedback:
    """Pass iff supervisor_route.selected_route == inputs['expected_route']."""
    expected = inputs["expected_route"]
    sup = next((s for s in trace.data.spans if s.name == "supervisor_route"), None)
    if sup is None:
        return Feedback(name="selected_correct_route", value=False,
                        rationale="no supervisor_route span")
    selected = sup.attributes.get("selected_route")
    available = sup.attributes.get("available_routes") or []
    if expected not in available and expected not in {"clarify", "refuse"}:
        return Feedback(name="selected_correct_route", value=False,
                        rationale=f"expected={expected!r} not in available={available!r}")
    return Feedback(
        name="selected_correct_route",
        value=selected == expected,
        rationale=f"selected={selected!r} expected={expected!r} available={available!r}",
    )
```

### 2. `delegation_payload_complete` (code-based, augmented with regex/keyword on sub-agent inputs)

Pass iff every entity in `inputs["expected_subtask"]` keyword set appears in the sub-agent span's input payload, and the payload does not include unrelated PII or full unredacted conversation history when the sub-task does not require it.

### 3. `synthesis_grounded_in_subagent_outputs` (LLM judge)

Use `writing-mlflow-judges` to author. Pass iff every named entity, numeric value, and policy clause in the final answer appears in at least one sub-agent span output. Fail iff the final answer adds a fact not present in any sub-agent output, or drops a fact in `expected_synthesis_facts`.

```python
import json
from mlflow.deployments import get_deploy_client

JUDGE = "endpoints:/databricks-meta-llama-3-3-70b-instruct"
client = get_deploy_client("databricks")

SYNTHESIS_JUDGE_PROMPT = """\
You judge whether the supervisor's final answer is grounded in its sub-agent outputs.
Question: {question}
Sub-agent outputs:
{sub_outputs}
Expected facts: {expected_facts}
Final answer: {answer}
Return JSON: {{"critique": "...", "result": "Pass" | "Fail"}}
"""


def _parent_is_supervisor(span, trace) -> bool:
    parent = next((s for s in trace.data.spans if s.span_id == span.parent_id), None)
    return parent is not None and parent.name == "supervisor_route"


def _call_judge(prompt: str) -> dict:
    resp = client.predict(endpoint=JUDGE, inputs={"messages": [{"role": "user", "content": prompt}]})
    obj = json.loads(resp["choices"][0]["message"]["content"])
    if obj.get("result") not in {"Pass", "Fail"}:
        raise ValueError(f"non-binary verdict: {obj!r}")
    return obj


@scorer
def synthesis_grounded_in_subagent_outputs(inputs, outputs, trace) -> Feedback:
    sub_outputs = [s.outputs for s in trace.data.spans
                   if s.parent_id and _parent_is_supervisor(s, trace)]
    prompt = SYNTHESIS_JUDGE_PROMPT.format(
        question=inputs["query"],
        sub_outputs="\n\n".join(map(str, sub_outputs)),
        answer=outputs["answer"],
        expected_facts=inputs.get("expected_synthesis_facts", []),
    )
    verdict = _call_judge(prompt)
    return Feedback(name="synthesis_grounded_in_subagent_outputs",
                    value=verdict["result"] == "Pass",
                    rationale=verdict["critique"])
```

Pass / Fail definition (verbatim in the judge prompt):

```
PASS: every named entity, number, and policy clause in the answer appears
in at least one sub-agent span output, and every fact in expected_facts
is present in the answer.
FAIL: any fact in the answer is absent from every sub-agent output, or
any fact in expected_facts is missing from the answer.
```

### 4. `route_loop_count_under_threshold` (code-based)

```python
def _max_alternation(seq: list[str]) -> int:
    """Longest run where two distinct values alternate, e.g. [A,B,A,B,A] = 5."""
    best = run = 1
    for i in range(1, len(seq)):
        if i >= 2 and seq[i] == seq[i - 2] and seq[i] != seq[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 2 if i >= 1 and seq[i] != seq[i - 1] else 1
    return best


@scorer
def route_loop_count_under_threshold(trace, max_depth: int = 3) -> Feedback:
    sup_spans = [s for s in trace.data.spans if s.name == "supervisor_route"]
    depth = max((s.attributes.get("loop_count", 1) for s in sup_spans), default=1)
    seq = [s.attributes.get("selected_route") for s in sup_spans]
    pingpong = _max_alternation(seq) > max_depth
    ok = depth <= max_depth and not pingpong
    return Feedback(
        name="route_loop_count_under_threshold",
        value=ok,
        rationale=f"depth={depth} max={max_depth} pingpong={pingpong} seq={seq}",
    )
```

### 5. `subagent_cost_within_budget` (code-based)

Sum `usage.cost_usd` across sub-agent spans; compare to per-route budget loaded from `<catalog>.<schema>.supervisor_route_budgets`. Reuse the cost extraction primitives from `evaluating-latency-cost` — do not reimplement token-to-cost conversion here.

## Slicing

Always report metrics sliced by:

- `expected_route` (per-route precision is the headline)
- `scenario` (single_route, multi_route, ambiguous, out_of_scope)
- `difficulty` (borderline rows are the signal; flat aggregate hides regressions)

Per-slice n ≥ 30 or mark the slice `insufficient_n`.

## 3-Tier Release Gate Inputs

Wire to `defining-release-gates` as a Databricks Asset Bundle job. The gate compares the Candidate `mlflow.genai.evaluate` run to the Champion baseline run on these signals:

| Tier | Metric | Threshold |
|------|--------|-----------|
| 1. Routing | per-route precision (every route) | ≥ Champion − 0.02 AND ≥ 0.85 absolute |
| 1. Routing | overall route accuracy | ≥ Champion − 0.01 |
| 2. Synthesis | `synthesis_grounded_in_subagent_outputs` TPR | ≥ 0.80 |
| 2. Synthesis | `synthesis_grounded_in_subagent_outputs` TNR | ≥ 0.80 |
| 2. Synthesis | `route_loop_count_under_threshold` pass rate | ≥ 0.99 |
| 3. Latency / cost | end-to-end latency p95 | ≤ Champion × 1.10 |
| 3. Latency / cost | sum-of-sub-agent cost p95 per request | ≤ Champion × 1.10 |

A regression on any tier blocks the alias swap. Tier 1 failure is a hard block; Tier 2 and 3 failures may be overridden only with a logged exception and re-calibration plan.

## Composes with

- mlflow:tracing — `mlflow.search_traces`, span attribute reads
- mlflow:genai-evaluate — running scorers against the route x scenario table
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- databricks:agents-deploy — sub-agent endpoint inventory and the supervisor endpoint itself
- databricks:unity-catalog — gold tables for `expected_route`, budgets, and metric outputs
- databricks:asset-bundles — release-gate job emission

## Output

Return:

1. The five scorer Python sources, ready to register.
2. The DDL + sample row for `<catalog>.<schema>.supervisor_route_eval_v<n>`.
3. A `mlflow.genai.evaluate` call site wiring all five scorers to the gold table and a labeled production-trace sample.
4. The per-route metrics SQL that writes `<catalog>.<schema>.supervisor_route_metrics`.
5. A handoff note pointing at `defining-release-gates` with the 3-tier threshold table above filled in with Champion values.

## Use when

- The agent surface has been confirmed Supervisor Agent (`supervisor_route` spans nested over sub-agent spans).
- The list of routes is fixed and the routing policy is documented.
- A labeled route x scenario sample exists or can be generated via `synthesizing-agent-eval-data`.
- A release gate is needed for promotion of a Candidate supervisor.

## Do not use when

- The agent is a single-agent custom agent (no `supervisor_route` span) — invoke `evaluating-custom-agents`.
- The reported failure is tool-runtime (wrong parameters, missing retries, MCP schema drift, UC function permission errors) — invoke `evaluating-tool-calling`.
- The routes are not enumerable — error-analyse first, then come back.
- No labeled route data exists and `synthesizing-agent-eval-data` has not been run.

## Anti-Patterns

- One holistic "supervisor quality" judge instead of separate route, delegation, synthesis, loop, and cost scorers.
- Scoring final-answer correctness without checking which sub-agent was called.
- LLM judge for `selected_correct_route` when `selected_route` is a string-equality check.
- Treating `available_routes` as fixed across traces without reading the span attribute.
- Aggregate route accuracy as the headline metric, hiding a collapsed minority route.
- Running the synthesis judge on the supervisor output without passing the sub-agent span outputs.
- Loop-count scorer that only checks depth and ignores ping-pong alternation.
- Cost scorer reimplemented per skill instead of deferring to `evaluating-latency-cost`.
- Promotion on overall pass rate without per-route precision floors.
- Reusing route x scenario rows as judge few-shots — that is data leakage into the synthesis judge.

## Example prompts

- "Score our Supervisor Agent across routing, synthesis, and loop containment."
- "Build a route x scenario gold table for our Genie + Knowledge Assistant supervisor."
- "Define a release gate that blocks if any single route's precision drops more than 2 points."
- "The supervisor keeps ping-ponging between Genie and the agent endpoint — write the loop scorer."
- "Wire synthesis groundedness to the sub-agent span outputs, not the final answer alone."
