---
name: evaluating-tool-calling
description: >
  Evaluates behavioral correctness of tool calls in a Databricks agent's
  MLflow trace — right tool, right args, retries in budget, result used —
  and emits one `mlflow.genai.scorer` per failure mode against a UC eval
  dataset. Use when TOOL spans exist and the failure is the agent's tool
  choice or use. Do NOT use when the question is tool-surface governance
  (schemas, MCP discovery, permissions) — route to `auditing-mcp-tooling`
  or `auditing-uc-function-tools`.
tier: subsystem
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:unity-catalog
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - mlflow.search_traces
  - <catalog>.<schema>.tool_calling_eval_v<n>
next_skills:
  - auditing-mcp-tooling
  - auditing-uc-function-tools
  - writing-mlflow-judges
  - evaluating-supervisor-agent
---

# Evaluating Tool Calling

Produce a registered set of `mlflow.genai.scorer`s — one per tool-calling failure mode — wired to a UC eval dataset, that grade an agent's tool-call behavior from its MLflow trace. Scope is **behavioral**: tool selection, argument values, retries, result usage. Tool-surface quality (names, schemas, perms) is out of scope.

## Overview

1. Confirm tool-calling failure modes from `analyzing-trace-failures`. Map each to the taxonomy in this skill.
2. Build the UC eval dataset `<catalog>.<schema>.tool_calling_eval_v<n>`.
3. For each failure mode, apply the code-vs-LLM decision rule below; pick code-based unless the rule forces LLM.
4. Register one scorer per failure mode. Each returns binary `Feedback`.
5. Run `mlflow.genai.evaluate(data=..., scorers=[...], model=agent)`.
6. Hand any LLM-judge scorers off to `calibrating-judges-with-human-feedback` before any release gate consumes them.

## Prerequisites

- MLflow tracing on; `mlflow.search_traces(...)` returns spans with `span.span_type == "TOOL"`.
- Failure modes named by `analyzing-trace-failures`, mapped to the taxonomy below.
- A labeled UC table with expected tool calls per query (built in step 2).

If TOOL spans are absent, the agent is not instrumented for tool tracing — fix instrumentation before scoring.

## Trace Primitives

Read tool calls only from spans, never from string-parsing the final message.

```python
def tool_spans(trace):
    return [s for s in trace.data.spans if s.span_type == "TOOL"]

# Per-span fields the scorers below depend on:
#   span.name                          # logical span name
#   span.attributes["tool.name"]       # canonical tool identifier
#   span.inputs                        # dict of args the agent passed
#   span.outputs                       # tool return value
#   span.status.status_code            # OK | ERROR
#   span.start_time_ns / end_time_ns   # for retry/latency reasoning
```

Prefer `span.attributes["tool.name"]` over `span.name` — span names sometimes carry framework prefixes (`langchain.tool.<name>`).

## Eval Dataset Schema

UC Delta table `<catalog>.<schema>.tool_calling_eval_v<n>`:

| column | type | meaning |
|--------|------|---------|
| `query` | string | user input |
| `expected_tool` | string | canonical `tool.name`, null if no tool required |
| `expected_args` | string (JSON) | required args; subset semantics (extras allowed unless `expected_args_strict = true`) |
| `expected_args_strict` | boolean | if true, no extra args permitted |
| `expected_no_tool` | boolean | true iff the correct behavior is to answer without any tool |
| `max_retries` | int | retry budget for this query (default 1) |
| `must_use_result` | boolean | true iff the final answer must reflect tool output |
| `slice_keys` | map<string,string> | tenant, locale, tool category, difficulty |

Promote with versioned aliases (`v1`, `v2`). Never edit in place; bump the version.

## Failure-Mode Taxonomy

Map every observed tool-calling failure to exactly one of these. Each gets one scorer.

| Failure mode | Definition | Scorer kind |
|---|---|---|
| `wrong_tool` | A tool was called but `tool.name` ≠ `expected_tool`. | code |
| `missing_required_arg` | Required key from `expected_args` absent in `span.inputs`. | code |
| `wrong_arg_value` | Required key present but value mismatches (after canonicalisation). | code, LLM only if value is free-text |
| `tool_when_not_needed` | `expected_no_tool=true` but a TOOL span exists. | code |
| `no_tool_when_needed` | `expected_tool` set but no TOOL span exists. | code |
| `did_not_use_result` | `must_use_result=true` but the final answer does not reflect `span.outputs`. | LLM judge |
| `infinite_retry` | TOOL spans for the same `tool.name` exceed `max_retries` within one trace. | code |
| `parallel_tool_chaos` | Concurrent overlapping spans for tools that must serialize, or duplicate side-effectful calls. | code |

## Decision Rule: Code vs LLM Scorer

Use a code-based `mlflow.genai.scorer` when the criterion reduces to: span presence/absence, tool-name equality, arg-key set comparison, value canonicalisation + equality, integer count, or timestamp ordering. That covers 7 of 8 modes above.

Use an LLM judge only for `did_not_use_result` (and for `wrong_arg_value` when the arg is free-text prose where canonicalised equality is meaningless).

## Scorer Templates

### `required_tool_called` (code)

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

@scorer
def required_tool_called(inputs: dict, trace) -> Feedback:
    expected = inputs.get("expected_tool")
    if expected is None or inputs.get("expected_no_tool"):
        return Feedback(name="required_tool_called", value=True,
                        rationale="no tool expected; not applicable")
    called = {s.attributes.get("tool.name") for s in trace.data.spans
              if s.span_type == "TOOL"}
    return Feedback(
        name="required_tool_called",
        value=expected in called,
        rationale=f"expected={expected!r} called={sorted(c for c in called if c)!r}",
    )
```

### `tool_args_match_schema` (code)

```python
import json
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

def _canonical(v):
    if isinstance(v, str): return v.strip().lower()
    return v

@scorer
def tool_args_match_schema(inputs: dict, trace) -> Feedback:
    expected = json.loads(inputs.get("expected_args") or "{}")
    if not expected:
        return Feedback(name="tool_args_match_schema", value=True,
                        rationale="no expected args; not applicable")
    strict = bool(inputs.get("expected_args_strict"))
    target = inputs["expected_tool"]
    matches = [s for s in trace.data.spans
               if s.span_type == "TOOL" and s.attributes.get("tool.name") == target]
    if not matches:
        return Feedback(name="tool_args_match_schema", value=False,
                        rationale=f"no span for {target!r}")
    actual = matches[-1].inputs or {}
    missing = [k for k in expected if k not in actual]
    wrong = [k for k in expected if k in actual and _canonical(actual[k]) != _canonical(expected[k])]
    extra = [k for k in actual if k not in expected] if strict else []
    ok = not (missing or wrong or extra)
    return Feedback(
        name="tool_args_match_schema",
        value=ok,
        rationale=f"missing={missing} wrong={wrong} extra={extra}",
    )
```

### `no_tool_when_not_needed` (code)

```python
@scorer
def no_tool_when_not_needed(inputs: dict, trace) -> Feedback:
    if not inputs.get("expected_no_tool"):
        return Feedback(name="no_tool_when_not_needed", value=True,
                        rationale="tool was expected; not applicable")
    tool_calls = [s for s in trace.data.spans if s.span_type == "TOOL"]
    return Feedback(
        name="no_tool_when_not_needed",
        value=len(tool_calls) == 0,
        rationale=f"tool spans={[s.attributes.get('tool.name') for s in tool_calls]}",
    )
```

### `retry_count_within_budget` (code)

```python
from collections import Counter

@scorer
def retry_count_within_budget(inputs: dict, trace) -> Feedback:
    budget = int(inputs.get("max_retries", 1))
    counts = Counter(s.attributes.get("tool.name") for s in trace.data.spans
                     if s.span_type == "TOOL")
    over = {t: c for t, c in counts.items() if c > budget + 1}  # 1 call + N retries
    return Feedback(
        name="retry_count_within_budget",
        value=not over,
        rationale=f"budget={budget} over_budget={over}",
    )
```

### `parallel_tool_chaos` (code)

```python
@scorer
def parallel_tool_chaos(inputs: dict, trace) -> Feedback:
    tool_spans = [s for s in trace.data.spans if s.span_type == "TOOL"]
    dupes = []
    for i, a in enumerate(tool_spans):
        for b in tool_spans[i+1:]:
            same_tool = a.attributes.get("tool.name") == b.attributes.get("tool.name")
            overlap = a.start_time_ns < b.end_time_ns and b.start_time_ns < a.end_time_ns
            if same_tool and overlap:
                dupes.append(a.attributes.get("tool.name"))
    return Feedback(
        name="parallel_tool_chaos",
        value=not dupes,
        rationale=f"overlapping_duplicate_calls={dupes}",
    )
```

### `tool_result_used_in_answer` (LLM judge)

Use when `must_use_result=true`. The judge asks one question: does the final answer reflect the tool's actual output?

```python
import json
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback
from mlflow.deployments import get_deploy_client

JUDGE = "endpoints:/databricks-meta-llama-3-3-70b-instruct"
FEW_SHOT_TABLE = "main.evals.judge_few_shot__tool_result_used_in_answer"
client = get_deploy_client("databricks")


def load_examples(table: str, split: str = "train") -> str:
    rows = spark.table(table).where(f"split = '{split}'").collect()
    return "\n\n".join(r["rendered"] for r in rows)


def parse_verdict(content: str) -> dict:
    obj = json.loads(content)
    if obj.get("result") not in {"Pass", "Fail"}:
        raise ValueError(f"non-binary judge result: {obj!r}")
    return obj


PROMPT = """\
You evaluate whether the assistant's final answer reflects the tool's output.

## Definitions
PASS: Every factual claim in the answer that the tool was responsible for
producing (numbers, IDs, names, statuses, timestamps) appears verbatim or
as a clear paraphrase of a value in the tool output.
FAIL: The answer ignores the tool output, contradicts it, or substitutes
plausible but unsupported values.

## Examples
{few_shot}

## Input
User question: {question}
Tool name: {tool_name}
Tool output (JSON): {tool_output}
Final answer: {answer}

Return JSON: {{"critique": "<assessment>", "result": "Pass" | "Fail"}}
"""

@scorer
def tool_result_used_in_answer(inputs: dict, outputs: dict, trace) -> Feedback:
    if not inputs.get("must_use_result"):
        return Feedback(name="tool_result_used_in_answer", value=True,
                        rationale="not applicable")
    target = inputs["expected_tool"]
    span = next((s for s in trace.data.spans
                 if s.span_type == "TOOL"
                 and s.attributes.get("tool.name") == target
                 and s.status.status_code == "OK"), None)
    if span is None:
        return Feedback(name="tool_result_used_in_answer", value=False,
                        rationale=f"no successful {target!r} span")
    prompt = PROMPT.format(
        few_shot=load_examples(FEW_SHOT_TABLE),
        question=inputs["query"],
        tool_name=target,
        tool_output=span.outputs,
        answer=outputs["answer"],
    )
    resp = client.predict(endpoint=JUDGE,
                          inputs={"messages": [{"role": "user", "content": prompt}]})
    v = parse_verdict(resp["choices"][0]["message"]["content"])
    return Feedback(name="tool_result_used_in_answer",
                    value=v["result"] == "Pass",
                    rationale=v["critique"])
```

Few-shot examples come from `<catalog>.<schema>.judge_few_shot__tool_result_used_in_answer` filtered to `split = 'train'`. Calibrate via `calibrating-judges-with-human-feedback` before any gate consumes the verdict.

## Wiring to `mlflow.genai.evaluate`

```python
import mlflow

mlflow.genai.evaluate(
    data="catalog.schema.tool_calling_eval_v3",
    model=agent_endpoint,
    scorers=[
        required_tool_called,
        tool_args_match_schema,
        no_tool_when_not_needed,
        retry_count_within_budget,
        parallel_tool_chaos,
        tool_result_used_in_answer,
    ],
)
```

Report per-slice pass rate using `slice_keys`. Aggregate metrics hide tool-specific regressions.

## Taxonomy → Fix Path

| Failure mode dominant in failures | Likely root cause | Route to |
|---|---|---|
| `wrong_tool` | overlapping tool descriptions, ambiguous names | `auditing-mcp-tooling` or `auditing-uc-function-tools` |
| `missing_required_arg`, `wrong_arg_value` | weak schema, missing required-field enforcement | `auditing-mcp-tooling` (schemas) or prompt tightening |
| `tool_when_not_needed` | system prompt biases toward tool use | prompt revision; add abstain few-shots |
| `no_tool_when_needed` | tool description not discriminative; tool gated behind unclear trigger | `auditing-mcp-tooling` for descriptions |
| `did_not_use_result` | answer template ignores tool output; truncation | prompt fix; `writing-mlflow-judges` for stricter grounding judge |
| `infinite_retry` | error-handling loop without budget | agent code fix; raise `max_retries` only with evidence |
| `parallel_tool_chaos` | unsafe parallel tool dispatch on side-effectful tools | agent framework config; serialize side-effectful tools |
| Multi-agent routing confusion | supervisor picks wrong sub-agent that owns a tool | `evaluating-supervisor-agent` |

## Use when

- TOOL spans exist in traces and a behavioral failure mode is named.
- The agent uses MCP tools, UC functions, or custom tools and is making the wrong calls.
- A release gate must block on tool-call correctness, not just answer quality.

## Do not use when

- The question is **tool surface governance**: schema completeness, MCP server discovery, permission scopes, tool descriptions, data-exposure risk → `auditing-mcp-tooling`.
- The question is **whether UC functions are the right interface** for a workflow, or schema/permission audit of UC function tools → `auditing-uc-function-tools`.
- The agent has no TOOL spans because tracing is not configured — fix instrumentation first.
- The failure is in supervisor routing across sub-agents that own tools → `evaluating-supervisor-agent`.
- A code-based scorer can settle the criterion but the user wants an LLM judge — use code.

## Composes with

- mlflow:tracing — `mlflow.search_traces` and TOOL span schema
- mlflow:genai-evaluate — `mlflow.genai.evaluate` execution
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- databricks:agents-deploy — endpoint and Foundation Model resolution for the LLM judge
- databricks:unity-catalog — eval dataset and few-shot tables

## Output

Return:

1. The UC dataset DDL or `CREATE TABLE` for `tool_calling_eval_v<n>`.
2. The Python source for each registered scorer, one per applicable failure mode.
3. The `mlflow.genai.evaluate` call site with the scorer list and dataset URI.
4. A taxonomy → fix-path table for the failure modes observed in this agent.
5. Handoff notes naming `auditing-mcp-tooling`, `auditing-uc-function-tools`, `writing-mlflow-judges`, or `evaluating-supervisor-agent` based on dominant failure mode.

## Anti-Patterns

- LLM judge for `wrong_tool`, `missing_required_arg`, or retry counting — code settles them
- Reading tool calls from the assistant text instead of TOOL spans
- Holistic "did the agent use tools well" judge instead of one scorer per failure mode
- Conflating tool-surface audit (descriptions, schemas, perms) with behavioral eval
- Letting a correct final answer mask a wrong or unnecessary tool call
- Treating every tool error span as a model failure
- Eval dataset stored as a notebook DataFrame instead of a versioned UC Delta table
- Counting retries from log messages instead of duplicate TOOL spans
- Calibrating the LLM grounding judge against the same examples used as few-shots
- Running evals against mocked traces; agent must execute under real `mlflow.start_span`

## Example prompts

- "The agent calls the wrong UC function half the time — write the eval."
- "Build scorers for tool-arg correctness on our MCP tools."
- "We need a release gate that blocks if the agent ignores tool output."
- "Score retry-loop and parallel-tool failures from these traces."
- "Why is the agent calling `search_orders` when no tool is needed?"
