---
name: writing-mlflow-judges
description: >
  Designs a binary pass/fail MLflow scorer (code-based or LLM judge) for
  one Databricks agent failure mode and emits a ready-to-register
  `mlflow.genai.scorer`. Use when a failure mode is identified from error
  analysis and a labeled training split exists. Do NOT use when the
  criterion can be checked by code alone, when the judge needs
  calibration first, or when error analysis has not yet named the
  failure mode.
tier: lifecycle
composes_with:
  - mlflow:scorers
  - mlflow:genai-evaluate
  - mlflow:tracing
  - databricks:agents-deploy
databricks_artifacts:
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - mlflow.genai.evaluate
next_skills:
  - calibrating-judges-with-human-feedback
  - synthesizing-agent-eval-data
  - defining-release-gates
---

# Writing MLflow Judges

Produce a registered `mlflow.genai.scorer` for one specific failure mode. Each scorer returns a binary `Feedback`. One scorer per failure mode. No multi-dimensional judges.

## Overview

1. Confirm the failure mode came from `analyzing-trace-failures`, not a guess.
2. Decide code-based scorer vs LLM judge using the decision rule below.
3. Identify the minimum trace fields needed to render a verdict.
4. Write the scorer (code or LLM-judge form below).
5. Reserve a labeled training split (10-20% of human labels) for few-shot examples; keep dev and test sets unseen.
6. Hand off to `calibrating-judges-with-human-feedback` for TPR/TNR validation before any release gate uses the scorer.

## Prerequisites

- The failure mode is named and observed in real traces (see `analyzing-trace-failures`).
- There are ≥20 Pass and ≥20 Fail human labels for this failure mode.
- The MLflow experiment is connected and `mlflow.search_traces(...)` returns spans containing the fields the scorer will read.

## Code-based vs LLM Judge

Use a code-based scorer when the criterion reduces to any of:

- regex, keyword, schema, JSON-validity, or format check
- exact match against a ground-truth field (SQL string equality after canonicalisation, expected tool name in the trace)
- numeric comparison (latency threshold, token budget, retrieval-recall@k against labeled gold chunks)
- API call (UC permission check, table existence, model registry alias resolution)

Otherwise use an LLM judge. Many criteria that look subjective collapse to keyword or schema checks — exhaust the code-based path first.

## Anatomy of an MLflow Scorer

Every scorer is a `@scorer`-decorated callable that returns a `Feedback` with `value: bool` and `rationale: str`. Register the scorer once and pass it to `mlflow.genai.evaluate(scorers=[...])`.

### Code-based scorer (template)

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

@scorer
def required_tool_called(inputs: dict, trace) -> Feedback:
    """Pass iff the expected tool appears in the trace's TOOL spans."""
    expected = inputs["expected_tool"]
    called = {span.name for span in trace.data.spans if span.span_type == "TOOL"}
    return Feedback(
        name="required_tool_called",
        value=expected in called,
        rationale=f"expected={expected!r} called={sorted(called)!r}",
    )
```

### LLM judge (template)

The LLM judge requires four components: criterion, pass/fail definitions, few-shot examples, structured output. The judge call must return JSON with `critique` before `result` — this forces the judge to articulate before committing.

```python
import json
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback
from mlflow.deployments import get_deploy_client

JUDGE = "endpoints:/databricks-meta-llama-3-3-70b-instruct"
FEW_SHOT_TABLE = "main.evals.judge_few_shot__citation_support"
client = get_deploy_client("databricks")


def load_examples(table: str, split: str = "train") -> str:
    rows = spark.table(table).where(f"split = '{split}'").collect()
    return "\n\n".join(r["rendered"] for r in rows)


def parse_verdict(content: str) -> dict:
    obj = json.loads(content)
    if obj.get("result") not in {"Pass", "Fail"}:
        raise ValueError(f"judge returned non-binary result: {obj!r}")
    return obj


PROMPT = """\
You evaluate whether the assistant's answer is supported by the retrieved
context for a Knowledge Assistant question.

## Definitions
PASS: Every numeric value, named entity, and policy clause in the answer
appears verbatim or as a clear paraphrase in at least one retrieved chunk.
FAIL: The answer contains a numeric value, named entity, or policy clause
that is absent from every retrieved chunk; or the answer asserts a fact
not derivable from the retrieved chunks.

## Examples
{few_shot}

## Input
Question: {question}
Retrieved chunks:
{chunks}
Answer: {answer}

Return JSON: {{"critique": "<detailed assessment>", "result": "Pass" | "Fail"}}
"""

FEW_SHOT = load_examples(FEW_SHOT_TABLE)


@scorer
def citation_support(inputs: dict, outputs: dict, retrieved_context: list[dict]) -> Feedback:
    prompt = PROMPT.format(
        few_shot=FEW_SHOT,
        question=inputs["question"],
        chunks="\n\n".join(c["page_content"] for c in retrieved_context),
        answer=outputs["answer"],
    )
    resp = client.predict(endpoint=JUDGE, inputs={"messages": [{"role": "user", "content": prompt}]})
    verdict = parse_verdict(resp["choices"][0]["message"]["content"])
    return Feedback(
        name="citation_support",
        value=verdict["result"] == "Pass",
        rationale=verdict["critique"],
    )
```

`load_examples` reads from a UC table such as `main.evals.judge_few_shot__<name>` filtered to rows tagged `split = 'train'`. Define it once at the top of the scorer module and reuse across judges.

## Pass / Fail Definitions

State exactly what counts as Pass and Fail. Both definitions come from the failure-mode description in error analysis. Definitions name the observable signal, not intent.

Bad: "PASS: the email is appropriate for the persona."

Good:
```
PASS: greeting matches persona register (formal for Luxury, warm-neutral
for First-Time, data-led for Investor); body uses no slang and no
unrequested jargon; closing matches greeting register.
FAIL: any of the above is violated, or the email mixes registers within
the same paragraph.
```

## Few-Shot Examples

- Source from the training split only. Reusing dev or test examples is data leakage and inflates alignment.
- Include ≥1 clear Pass, ≥1 clear Fail, and ≥1 borderline case. Borderline examples carry the most signal.
- 2–4 examples is typical. Returns plateau after 4–8.
- Each example carries a critique that explains what specifically determined the verdict, in the same style the judge will be asked to produce.

## Picking Trace Fields to Pass to the Judge

Feed only what the judge needs. Surface-specific selectors:

| Failure mode | Read from span | Pass to judge |
|--------------|----------------|---------------|
| Citation support (KA, RAG) | retrieval span output | question + answer + retrieved chunks |
| Genie SQL semantic correctness | `genie_query` span | NL question + emitted SQL + table schema |
| Supervisor routing | `supervisor_route` span | user request + selected sub-agent + sub-agents available |
| Tool parameter correctness | tool-call span input | tool name + JSON schema + emitted args |
| Knowledge Assistant abstention | retrieval span + final response | question + retrieved chunks + answer |
| Document Intelligence extraction | `parse_document` span output | source page text + extracted JSON + ground-truth field |
| Conversation coherence | full message list | dialog turns up to and including the failing turn |

For long documents, pass the relevant snippet, not the whole document.

## Model Selection for Judge

Start with the most capable Databricks Foundation Model endpoint available (`databricks-meta-llama-3-3-70b-instruct`, `databricks-claude-3-7-sonnet`). Optimise for cost only after `calibrating-judges-with-human-feedback` confirms TPR ≥ 0.8 and TNR ≥ 0.8 on the held-out test set.

## Use when

- Error analysis named a single failure mode.
- ≥20 Pass and ≥20 Fail human labels exist.
- The criterion is observable from inputs, outputs, retrieved context, tool calls, or spans.

## Do not use when

- The criterion can be checked entirely by code — write the code-based scorer directly.
- The failure mode has not yet been identified — run `analyzing-trace-failures` first.
- The judge has been written but not calibrated — route to `calibrating-judges-with-human-feedback` before trusting verdicts.
- The criterion is "is this helpful" or "is this good" — split into named failure modes.

## Composes with

- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- mlflow:genai-evaluate — for invoking the registered scorer in `mlflow.genai.evaluate`
- mlflow:tracing — span schema and `mlflow.search_traces` for trace-field selection
- databricks:agents-deploy — Foundation Model endpoint resolution for the judge call

## Output

Return:

1. The scorer's Python source, ready to register.
2. The pass/fail definitions, verbatim, ≤6 lines each.
3. The few-shot examples, sourced from `<catalog>.<schema>.judge_few_shot__<name>` with `split = 'train'`.
4. A `mlflow.genai.evaluate` call site that wires the scorer to an eval dataset.
5. A handoff note pointing at `calibrating-judges-with-human-feedback` with the dev/test split UC table names.

## Anti-Patterns

- Holistic "is this helpful" judge over the whole trace
- Likert 1-5, letter grades, or unbounded floats instead of binary
- Few-shot examples drawn from dev or test splits (leakage)
- Passing the entire document to the judge when only one chunk is relevant
- LLM judge for a criterion a regex, schema, or API check could enforce
- Judge written before error analysis identified the failure mode
- Judge that treats "Cannot determine" as Fail (mark abstain explicitly)
- Judge that infers hidden business intent not present in inputs
- Judge registered without a paired calibration run

## Example prompts

- "Write a citation-support judge for our Knowledge Assistant."
- "Create a scorer that checks the Supervisor routed to the right sub-agent."
- "I need a tool-parameter-correctness scorer for our UC function tool."
- "Design a Genie SQL semantic correctness judge against our gold queries."
- "We have 50 Pass and 50 Fail labels for tone — write the judge."
