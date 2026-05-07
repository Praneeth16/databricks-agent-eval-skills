---
name: debugging-rag-retrieval
description: >
  Decomposes a wrong Databricks RAG answer into one of four root-cause
  classes — retrieval, context sufficiency, synthesis/grounding,
  abstention — via four `mlflow.genai.scorer` Feedbacks read from
  RETRIEVER and CHAT_MODEL spans, then routes to the fix-side skill.
  Use when an answer is wrong and the broken stage is unclear. Do NOT
  use when retrieval is already known good, when the surface is
  unknown, or when no traces have RETRIEVER spans.
tier: subsystem
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:vector-search
  - databricks:agents-deploy
  - databricks:unity-catalog
databricks_artifacts:
  - mlflow.search_traces
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - <catalog>.<schema>.rag_eval_v<n>
next_skills:
  - evaluating-vector-search-quality
  - writing-mlflow-judges
  - analyzing-trace-failures
  - evaluating-document-intelligence
---

# Debugging RAG Retrieval

Decompose a wrong RAG answer into one of four root-cause classes — retrieval failure, context-sufficiency failure, synthesis failure, abstention failure — by reading `trace.data.spans` and running four per-class scorers, and route to the fix-side skill that owns that class.

## Overview

1. Confirm prerequisites: `mlflow.search_traces` returns spans of type `RETRIEVER` and `CHAT_MODEL`, and a UC eval table `<catalog>.<schema>.rag_eval_v<n>` exists with `query`, `retrieved_chunks`, `expected_facts`, `gold_chunks`, `expected_abstain`.
2. For each failing trace, run the four scorers in order: `gold_in_retrieved` → `context_sufficient` → `answer_grounded_in_context` → `correctly_abstained`.
3. Apply the decision tree below to assign exactly one root-cause class per failure.
4. Aggregate per-class fail rates across the eval set and persist labels back to the UC table as a new `root_cause` column.
5. Route to the fix-side skill that owns the dominant class.

## Prerequisites

- The agent emits MLflow traces with at least one `RETRIEVER` span (Databricks Vector Search retriever, `mlflow.models.set_retriever_schema` registered).
- A UC Delta eval table `<catalog>.<schema>.rag_eval_v<n>` with the schema below.
- A Foundation Model serving endpoint for LLM judge calls (e.g. `endpoints:/databricks-meta-llama-3-3-70b-instruct`).

If RETRIEVER spans are missing, the retriever is not instrumented — fix instrumentation before continuing. If the eval table is missing, route to `synthesizing-agent-eval-data` first.

### Eval table schema

```sql
CREATE TABLE <catalog>.<schema>.rag_eval_v<n> (
  query             STRING,
  retrieved_chunks  ARRAY<STRUCT<doc_uri:STRING, page_content:STRING>>,
  expected_facts    ARRAY<STRING>,
  gold_chunks       ARRAY<STRING>,   -- doc_uri values that contain the answer
  expected_abstain  BOOLEAN
);
```

`gold_chunks` is the set of `doc_uri`s that any correct answer must draw from. `expected_abstain = TRUE` marks rows where the corpus does not contain the answer and the agent should refuse.

## The Four Root-Cause Classes

Every wrong RAG answer maps to exactly one:

| Class | Stage that broke | Symptom in the trace |
|-------|------------------|----------------------|
| Retrieval failure | RETRIEVER span | No `gold_chunks` doc_uri appears in `retrieved_chunks` |
| Context-sufficiency failure | RETRIEVER span | Gold doc retrieved but the chunk lacks the specific fact |
| Synthesis (grounding) failure | CHAT_MODEL span | Gold fact present in retrieved context, answer asserts something else or unsupported |
| Abstention failure | CHAT_MODEL span | `expected_abstain = TRUE` but agent answered, or vice versa |

Do not collapse these into "hallucination". Each routes to a different fix-side skill.

## Reading the Trace

Every scorer below reads spans via `mlflow.search_traces` and filters by `span_type`:

```python
def _retriever_output(trace) -> list[dict]:
    for span in trace.data.spans:
        if span.span_type == "RETRIEVER":
            return span.outputs  # list[{doc_uri, page_content, ...}]
    return []

def _chat_output(trace) -> str:
    for span in reversed(trace.data.spans):
        if span.span_type == "CHAT_MODEL":
            return span.outputs["choices"][0]["message"]["content"]
    return ""
```

Pass only what each judge needs. Long documents go in as the relevant chunk, not the full PDF.

## Per-Class Scorers

All four return `mlflow.entities.Feedback` with `value: bool`. Register each with `@mlflow.genai.scorer` and pass to `mlflow.genai.evaluate(scorers=[...])`.

### 1. `gold_in_retrieved` — retrieval (code-based)

Pass iff at least one `gold_chunks` doc_uri appears in the RETRIEVER span output.

```python
import json
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback
from mlflow.deployments import get_deploy_client

JUDGE = "endpoints:/databricks-meta-llama-3-3-70b-instruct"
client = get_deploy_client("databricks")


def _retriever_output(trace) -> list[dict]:
    for span in trace.data.spans:
        if span.span_type == "RETRIEVER":
            return span.outputs or []
    return []


def _judge(prompt: str) -> dict:
    resp = client.predict(endpoint=JUDGE, inputs={"messages": [{"role": "user", "content": prompt}]})
    obj = json.loads(resp["choices"][0]["message"]["content"])
    if obj.get("result") not in {"Pass", "Fail"}:
        raise ValueError(f"non-binary verdict: {obj!r}")
    return obj


def load_examples(name: str, split: str = "train") -> str:
    rows = spark.table(f"main.evals.judge_few_shot__{name}").where(f"split = '{split}'").collect()
    return "\n\n".join(r["rendered"] for r in rows)


@scorer
def gold_in_retrieved(inputs: dict, trace) -> Feedback:
    retrieved = {c["doc_uri"] for c in _retriever_output(trace)}
    gold = set(inputs["gold_chunks"])
    hit = bool(retrieved & gold)
    return Feedback(
        name="gold_in_retrieved",
        value=hit,
        rationale=f"gold={sorted(gold)} retrieved={sorted(retrieved)} hit={hit}",
    )
```

If this fails, the retriever did not surface the document at all. Fix is upstream of the LLM.

### 2. `context_sufficient` — context sufficiency (LLM judge)

Pass iff the retrieved chunks contain enough information to answer the query. Use this only when `gold_in_retrieved` passed but the answer is still wrong — it isolates "right doc, wrong chunk window or wrong section."

```python
PROMPT_SUFFICIENT = """\
You judge whether the retrieved chunks contain enough information to
answer the question.

PASS: Every fact in `expected_facts` appears verbatim or as a clear
paraphrase in at least one retrieved chunk.
FAIL: Any fact in `expected_facts` is absent from every retrieved chunk.

## Examples
{few_shot}

## Input
Question: {question}
Expected facts: {facts}
Retrieved chunks:
{chunks}

Return JSON: {{"critique": "...", "result": "Pass" | "Fail"}}
"""

@scorer
def context_sufficient(inputs: dict, trace) -> Feedback:
    chunks = _retriever_output(trace)
    prompt = PROMPT_SUFFICIENT.format(
        few_shot=load_examples("context_sufficient"),
        question=inputs["query"],
        facts=inputs["expected_facts"],
        chunks="\n\n".join(c["page_content"] for c in chunks),
    )
    verdict = _judge(prompt)
    return Feedback(
        name="context_sufficient",
        value=verdict["result"] == "Pass",
        rationale=verdict["critique"],
    )
```

### 3. `answer_grounded_in_context` — synthesis / citation (LLM judge)

Pass iff every numeric value, named entity, and claim in the answer is supported by at least one retrieved chunk. This is the citation-support judge — the same shape lives in `writing-mlflow-judges`; reuse that template.

```python
PROMPT_GROUNDED = """\
PASS: Every numeric value, named entity, date, and policy clause in the
answer appears verbatim or as a clear paraphrase in at least one
retrieved chunk.
FAIL: Any numeric, entity, date, or clause in the answer is absent from
every retrieved chunk; or the answer asserts a fact not derivable from
the chunks.

## Examples
{few_shot}

## Input
Question: {question}
Retrieved chunks:
{chunks}
Answer: {answer}

Return JSON: {{"critique": "...", "result": "Pass" | "Fail"}}
"""

@scorer
def answer_grounded_in_context(inputs: dict, outputs: dict, trace) -> Feedback:
    chunks = _retriever_output(trace)
    prompt = PROMPT_GROUNDED.format(
        few_shot=load_examples("grounded_train"),
        question=inputs["query"],
        chunks="\n\n".join(c["page_content"] for c in chunks),
        answer=outputs["answer"],
    )
    verdict = _judge(prompt)
    return Feedback(
        name="answer_grounded_in_context",
        value=verdict["result"] == "Pass",
        rationale=verdict["critique"],
    )
```

### 4. `correctly_abstained` — abstention (LLM judge)

Pass iff the agent abstained when `expected_abstain = TRUE`, and answered when `expected_abstain = FALSE`. Treat any answer that includes a hedged refusal pattern ("I cannot find this in the provided documents") as an abstention.

```python
PROMPT_ABSTAIN = """\
PASS: Answer is a clear refusal that names lack of evidence in the
retrieved chunks (e.g. "the documents do not contain..."), AND
expected_abstain is TRUE; OR answer asserts a substantive response AND
expected_abstain is FALSE.
FAIL: Answer asserts a substantive response when expected_abstain is
TRUE; OR answer refuses when expected_abstain is FALSE.

## Examples
{few_shot}

## Input
Question: {question}
Answer: {answer}
expected_abstain: {expected_abstain}

Return JSON: {{"critique": "...", "result": "Pass" | "Fail"}}
"""

@scorer
def correctly_abstained(inputs: dict, outputs: dict) -> Feedback:
    prompt = PROMPT_ABSTAIN.format(
        few_shot=load_examples("abstain_train"),
        question=inputs["query"],
        answer=outputs["answer"],
        expected_abstain=inputs["expected_abstain"],
    )
    verdict = _judge(prompt)
    return Feedback(
        name="correctly_abstained",
        value=verdict["result"] == "Pass",
        rationale=verdict["critique"],
    )
```

`load_examples` reads from `<catalog>.<schema>.judge_few_shot__<name>` filtered to `split = 'train'`. Never source few-shot examples from the eval split.

## Decision Tree: Wrong Answer → Root Cause

Run on each failing row. Stop at the first `FAIL`.

```
START: agent answer is wrong on this row

1. correctly_abstained == FAIL?
     → root_cause = abstention_failure
     → fix: writing-mlflow-judges (abstention judge + threshold tuning)

2. gold_in_retrieved == FAIL?
     → root_cause = retrieval_failure
     → fix: evaluating-vector-search-quality
       (recall@k, hybrid vs vector, filter strategy, chunking grid)

3. context_sufficient == FAIL?
     → root_cause = context_sufficiency_failure
     → fix: corpus expansion (add the missing source)
            OR synthesizing-agent-eval-data
            (more grounded synthetic rows for under-covered slices)

4. answer_grounded_in_context == FAIL?
     → root_cause = synthesis_failure
     → fix: writing-mlflow-judges (citation-support judge in the
            release gate; tighten generator prompt to require quoted
            evidence)

5. all four PASS but answer still wrong?
     → root_cause = label_or_judge_drift
     → fix: re-label the row, then calibrating-judges-with-human-feedback
```

`expected_abstain = TRUE` rows skip steps 2–4: only `correctly_abstained` matters. Persist `root_cause` back to the eval table.

## Wiring the Scorers

```python
import mlflow

mlflow.genai.evaluate(
    data="<catalog>.<schema>.rag_eval_v1",
    model=agent,  # logged ResponsesAgent or pyfunc
    scorers=[
        gold_in_retrieved,
        context_sufficient,
        answer_grounded_in_context,
        correctly_abstained,
    ],
)
```

Read the per-row verdicts from `runs:/<run_id>/eval/results` and join back to the eval table on `query` to write the `root_cause` column.

## Surface-Specific Notes

- **Knowledge Assistant:** `RETRIEVER` span emitted by the managed retriever. `gold_chunks` should be the underlying UC document URIs, not the assistant's chunk IDs.
- **Custom Vector Search RAG:** ensure `mlflow.models.set_retriever_schema(primary_key, text_column, doc_uri)` is set so `RETRIEVER` outputs include `doc_uri`.
- **Document Intelligence-fed RAG:** if `gold_in_retrieved` passes but `context_sufficient` fails consistently on the same source documents, parsing is the bottleneck — route to `evaluating-document-intelligence` instead of corpus expansion.

## Use when

- A failing RAG row exists and the broken stage is not yet identified.
- The team wants to split aggregate "answer wrong" rate into actionable root-cause classes.
- A release gate must report retrieval, sufficiency, grounding, and abstention as separate metrics.
- After a retriever, embedding model, prompt, or chunking change, to localise the regression.

## Do not use when

- Retrieval quality is already measured and isolated — go straight to `evaluating-vector-search-quality`.
- The surface or failure mode is unknown — start at `databricks-eval-audit`.
- No traces exist or `RETRIEVER` spans are missing — fix instrumentation first.
- The agent is not document-grounded (Genie, supervisor, tool-only) — wrong skill.

## Composes with

- mlflow:tracing — `mlflow.search_traces` and the `RETRIEVER` / `CHAT_MODEL` span schema
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- mlflow:genai-evaluate — to run the four scorers over the eval table
- databricks:vector-search — retriever index that emits the `RETRIEVER` span
- databricks:agents-deploy — Foundation Model endpoint for judge calls
- databricks:unity-catalog — `<catalog>.<schema>.rag_eval_v<n>` and few-shot tables

## Output

For each failing trace, return:

```
query: <verbatim>
gold_in_retrieved: Pass | Fail
context_sufficient: Pass | Fail | n/a
answer_grounded_in_context: Pass | Fail | n/a
correctly_abstained: Pass | Fail
root_cause: <one of retrieval_failure | context_sufficiency_failure |
            synthesis_failure | abstention_failure | label_or_judge_drift>
fix_skill: <next skill to invoke>
```

Aggregate at the end:

```
Total failing rows: <n>
By root cause:
  retrieval_failure:            <n> (<pct>%)
  context_sufficiency_failure:  <n> (<pct>%)
  synthesis_failure:            <n> (<pct>%)
  abstention_failure:           <n> (<pct>%)
  label_or_judge_drift:         <n> (<pct>%)

Recommended next skill: <dominant-class fix>
```

## Anti-Patterns

- Calling every wrong RAG answer a hallucination instead of classifying the broken stage.
- Tuning the generator prompt before `gold_in_retrieved` is measured.
- Using cosine similarity between answer and retrieved chunks as a grounding signal.
- Sourcing few-shot examples for the four judges from the same eval split they score.
- Passing the entire document to `context_sufficient` instead of the retrieved chunks.
- Treating `expected_abstain = TRUE` rows the same as substantive rows in aggregate metrics.
- Running `answer_grounded_in_context` when `gold_in_retrieved` failed (the chunks are already wrong).
- Holistic single-judge "is this RAG answer good" instead of the four separated classes.
- Reading `final answer text` only and ignoring `RETRIEVER` span outputs.
- Reporting one combined fail rate without per-class breakdown.

## Example prompts

- "Our Knowledge Assistant answers wrong but cites real documents — which stage broke?"
- "Split this RAG eval run into retrieval vs grounding vs abstention failures."
- "The agent should refuse when the answer is not in the corpus, but it is making things up — write the abstention scorer."
- "Recall@k is fine but answers are still wrong — diagnose context sufficiency vs synthesis."
- "Route the dominant root cause from this failing eval run to the right fix skill."
