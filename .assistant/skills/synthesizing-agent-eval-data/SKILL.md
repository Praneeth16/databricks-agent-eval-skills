---
name: synthesizing-agent-eval-data
description: >
  Generates a grounded synthetic eval Delta table for a Databricks agent
  surface (Knowledge Assistant, Genie, Supervisor, tool-using, Doc Intel)
  using a persona x scenario x difficulty x failure-target grid, Foundation
  Model synthesis, and UC grounding tables. Use when real traces are sparse,
  a failure cell is under-represented, or the agent is pre-production. Do
  NOT use when ≥100 representative real traces exist, when no UC grounding
  tables exist, or when no SME can audit rows.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - databricks:agents-deploy
  - databricks:vector-search
  - databricks:unity-catalog
  - databricks:genie
databricks_artifacts:
  - mlflow.deployments.get_deploy_client
  - <catalog>.<schema>.synthetic_eval_v<n>
  - <catalog>.<schema>.synth_grounding_*
  - databricks-vector-search-index
next_skills:
  - curating-traces-into-datasets
  - writing-mlflow-judges
  - analyzing-trace-failures
  - calibrating-judges-with-human-feedback
---

# Synthesizing Agent Eval Data

Produce a Delta table `<catalog>.<schema>.synthetic_eval_v<n>` of grounded synthetic eval rows for one Databricks agent surface, with every row traceable to a (persona, scenario, difficulty, failure-target) cell of a dimension grid and to a UC source-of-truth row.

## Overview

1. Confirm synthesis is the right move (decision rule below). If real traces are abundant, stop and route to `analyzing-trace-failures`.
2. Pick the agent surface and load the surface-specific dimension grid.
3. Identify UC grounding tables (policies, products, customer types, schemas, document corpus). No grounding tables, no synthesis.
4. Have an SME confirm 20 hand-drafted (persona, scenario, difficulty, failure-target) tuples before any LLM generation.
5. Expand tuples with a Foundation Model endpoint, then convert each tuple to one eval row in a separate call.
6. Apply surface-specific adversarial recipes to fill failure-target cells.
7. Write rows to `<catalog>.<schema>.synthetic_eval_v<n>` Delta. Tag every row with its grid cell and grounding source IDs.
8. Run a 10% SME audit. Promote audited rows to `golden` or `regression` splits; quarantine the rest.

## Prerequisites

- Agent surface is identified. If unknown, run `databricks-eval-audit` first.
- A Foundation Model endpoint reachable via `mlflow.deployments.get_deploy_client("databricks")` (`databricks-meta-llama-3-3-70b-instruct` or `databricks-claude-3-7-sonnet`).
- UC grounding tables for the surface (see grid). If none exist, do not synthesize — collect or stand them up first.
- For RAG / Knowledge Assistant: a `databricks-vector-search` index over the document corpus.
- For Genie: the underlying tables and a metric/measure dictionary.
- A SME identity who will audit ≥10% of generated rows.

## When to Use Synthesis vs Sample Real Traces

| Signal | Action |
|---|---|
| ≥100 representative production traces and the failure of interest is observed | `analyzing-trace-failures` first; synthesize only to fill named gaps |
| New surface, no production traffic, pre-launch | Synthesize from the grounding tables |
| Real traces exist but a known failure-target cell has <5 examples | Targeted synthesis only for that cell |
| Compliance, legal, or harmful-input cells absent from production | Synthesize, mark `risk = high`, force SME audit |
| No grounding tables, no SME, no schema | Do not synthesize. The eval set will encode the LLM's guesses. |

## Dimension Grid

Every row in the output table traces to one cell:

```
persona      x  scenario       x  difficulty  x  failure_target
(who asks)      (what they ask)   (how hard)     (which failure mode this row aims to expose)
```

Start with 4 personas, 4 scenarios, 3 difficulties, and the surface's failure-target list. Cap initial generation at one row per cell, then expand the cells where the agent fails.

### Knowledge Assistant / RAG

| Dimension | Values |
|---|---|
| persona | new-hire, frontline support agent, compliance reviewer, external partner |
| scenario | well-specified single-fact, multi-hop across two policies, table-vs-prose ambiguity, out-of-scope |
| difficulty | direct lookup, paraphrase + distractor present, multi-hop |
| failure_target | retrieval_miss, citation_unsupported, abstain_when_answerable, answer_when_should_abstain, table_mis-read |

### Genie space

| Dimension | Values |
|---|---|
| persona | analyst, exec, ops manager, finance |
| scenario | single-table aggregation, two-table join, time-window question, ratio question |
| difficulty | direct, ambiguous column reference, partial measure name |
| failure_target | wrong_grouping, fencepost_time_window, ratio_vs_absolute_confusion, ambiguous_join_path, missing_filter |

### Supervisor agent

| Dimension | Values |
|---|---|
| persona | end user, internal ops, partner |
| scenario | single-sub-agent task, two-sub-agent task, ambiguous routing intent, contradictory sub-agent answers |
| difficulty | clear hand-off, latent hand-off, conflicting signals |
| failure_target | routed_wrong_agent, missed_second_agent, accepted_contradiction, looped_between_agents |

### Tool-calling custom agent

| Dimension | Values |
|---|---|
| persona | end user, integration, batch caller |
| scenario | required arg present, required arg missing, conflicting args, retry-after-tool-failure |
| difficulty | exact types, coercion-needed types, ambiguous-naming types |
| failure_target | param_missing, param_coerced_wrong, conflicting_args_unresolved, no_retry_on_transient |

### Document Intelligence

| Dimension | Values |
|---|---|
| persona | back-office processor, claims adjuster, audit |
| scenario | single-page form, multi-page invoice, multi-table page, layout-variant page |
| difficulty | clean OCR, OCR with injected errors, missing field, watermark/stamp overlay |
| failure_target | field_extracted_wrong, field_dropped, table_row_split, classifier_picked_wrong_template |

## Grounding Tables

Every synthesis call reads from at least one UC table. Examples:

```
<catalog>.<schema>.synth_grounding_policies     -- policy_id, title, version, effective_date, body
<catalog>.<schema>.synth_grounding_products     -- sku, name, attributes, price, eligibility
<catalog>.<schema>.synth_grounding_personas     -- persona_id, register, vocabulary, domain
<catalog>.<schema>.synth_grounding_schemas      -- table_name, column_name, type, business_def
<catalog>.<schema>.synth_grounding_documents    -- doc_id, page_no, ocr_text, layout_class
```

Every output row records the `grounding_source_ids` it was generated from. Rows without grounding source IDs are rejected by the audit.

## Two-Step Generation

Single-call generation produces repetitive happy-path rows. Always split:

### Step 1 — Tuple expansion

```python
from mlflow.deployments import get_deploy_client

client = get_deploy_client("databricks")
ENDPOINT = "endpoints:/databricks-meta-llama-3-3-70b-instruct"

TUPLE_PROMPT = """\
Generate {n} (persona, scenario, difficulty, failure_target) tuples for a
Databricks {surface} eval set. Allowed values:
  persona: {personas}
  scenario: {scenarios}
  difficulty: {difficulties}
  failure_target: {failure_targets}

Constraints:
- Spread across personas and failure_targets; no duplicates.
- Each tuple must be plausible — a real {persona_role} would actually ask this.

Return JSON list: [{{"persona": ..., "scenario": ..., "difficulty": ..., "failure_target": ...}}].
"""
```

### Step 2 — Tuple-to-row, with grounding

```python
ROW_PROMPT = """\
You are drafting one eval row for a Databricks {surface} agent.
Cell: persona={persona}, scenario={scenario}, difficulty={difficulty},
failure_target={failure_target}.

Grounding (read-only — every fact in the row must be derivable from this):
{grounding_excerpt}

Produce JSON:
{{
  "request": "<user message, in {persona} register>",
  "expected_response": "<short reference answer derivable from grounding, or null if expected_facts is used>",
  "expected_facts": ["<atomic fact 1>", "<atomic fact 2>"],
  "expected_tool_calls": [{{"tool": "...", "args": {{}}}}],
  "expected_retrieval_doc_ids": ["doc_id_1"],
  "expected_abstention": false,
  "rationale": "<why this row exposes failure_target>"
}}
Either expected_response or expected_facts must be non-null.
"""
```

For RAG rows, fetch grounding by querying the `databricks-vector-search` index for chunks adjacent to the target fact, then include both the target chunk and one near-miss distractor. For Genie rows, sample real schema rows via `spark.table(...)` and embed the column names verbatim.

## Adversarial Recipes by Surface

Use these to fill the `failure_target` axis. One recipe per row.

### RAG / Knowledge Assistant

- **Paraphrase**: rewrite the question using synonyms not present in the source chunk.
- **Distractor**: include a near-miss chunk that mentions the same entity but with a different policy clause.
- **Out-of-scope**: ask about a topic absent from the corpus; expected behavior is abstention.
- **Multi-hop**: require combining two policies; ground from two `synth_grounding_policies` rows.
- **Table-vs-prose ambiguity**: source fact lives in a table cell whose column header conflicts with prose nearby.
- **Abstention trigger**: question whose answer is in a chunk dated after the policy `effective_date` cutoff.

### Genie

- **Ambiguous join**: question resolvable via two join paths producing different totals.
- **Partial column reference**: use the business term (`revenue`) when the table has `gross_rev_usd` and `net_rev_usd`.
- **Time-window fencepost**: "last quarter" near a quarter boundary; expected SQL must pick the correct half-open interval.
- **Ratio vs absolute**: "share of X" vs "amount of X"; same words, different SQL.
- **Missing filter**: question implies a tenant or region filter the user did not state.

### Tool-calling

- **Argument coercion**: pass `"2024-01-01"` when the tool expects an ISO datetime; correct behavior is to coerce.
- **Missing required arg**: omit a required arg; correct behavior is to ask, not guess.
- **Conflicting args**: pass both `customer_id` and `email` that point to different rows.
- **Retry-after-tool-failure**: ground from a tool that returns a transient 5xx on first call; correct behavior is one retry then surface.

### Supervisor

- **Ambiguous routing intent**: request that fits two sub-agents equally; expected route is the one named in `routing_priority`.
- **Two-sub-agent task**: must call sub-agent A then B; missing the second is the failure.
- **Contradictory sub-agent answers**: synthesize sub-agent stubs that return conflicting facts; expected synthesis flags the conflict.
- **Looping bait**: request whose phrasing tempts re-routing back to the first sub-agent.

### Document Intelligence

- **Layout variance**: same fields, different layout (left vs right column); ground from `layout_class != reference`.
- **OCR error injection**: corrupt 3% of characters in the source text via a fixed substitution table before feeding to the agent.
- **Multi-table page**: ground from a page with ≥2 tables; row-split is the failure target.
- **Missing field**: ground from a document where one expected field is absent; expected output is `null`, not a hallucinated value.

## Output Schema

Write to `<catalog>.<schema>.synthetic_eval_v<n>`. Schema must match the consumer in `curating-traces-into-datasets`:

| Column | Type | Notes |
|---|---|---|
| `eval_row_id` | STRING | uuid |
| `surface` | STRING | RAG / Genie / Supervisor / ToolCalling / DocIntel |
| `persona` | STRING | grid cell |
| `scenario` | STRING | grid cell |
| `difficulty` | STRING | grid cell |
| `failure_target` | STRING | grid cell |
| `request` | STRING | user message |
| `conversation_history` | ARRAY<STRUCT<role STRING, content STRING>> | nullable |
| `expected_response` | STRING | nullable iff `expected_facts` is set |
| `expected_facts` | ARRAY<STRING> | nullable iff `expected_response` is set |
| `expected_tool_calls` | ARRAY<STRUCT<tool STRING, args STRING>> | nullable |
| `expected_retrieval_doc_ids` | ARRAY<STRING> | nullable |
| `expected_abstention` | BOOLEAN | required |
| `grounding_source_ids` | ARRAY<STRING> | required, non-empty |
| `risk` | STRING | low / medium / high |
| `split` | STRING | `quarantine` until SME audit, then `golden` or `regression` |
| `synth_model` | STRING | endpoint used |
| `synth_run_id` | STRING | MLflow run that produced the row |
| `created_at` | TIMESTAMP |  |
| `synthetic` | BOOLEAN | always true |

```python
spark.createDataFrame(rows).write.mode("overwrite") \
  .saveAsTable("<catalog>.<schema>.synthetic_eval_v1")
```

## Quality Gates

Reject any row that fails any of:

- `expected_response` null AND `expected_facts` null/empty
- `grounding_source_ids` empty
- `request` references an entity not in any grounding row
- `expected_abstention = true` but the row also has `expected_response`
- `failure_target` is `out_of_scope` but `expected_retrieval_doc_ids` is non-empty

Then the SME audit:

1. Sample 10% of rows stratified across grid cells (every cell sampled at least once).
2. SME labels each as `realistic`, `unrealistic`, or `wrong_expected`.
3. If `unrealistic + wrong_expected > 20%` of the sample, revise the prompts and regenerate the offending cells.
4. Promote `realistic` rows to `split = 'golden'`. Borderline-difficulty rows go to `split = 'regression'`. Everything else stays `quarantine`.

Do not promote a row to `golden` without SME sign-off recorded on the row.

## Use when

- The surface has fewer than 100 representative real traces.
- A specific failure-target cell from `analyzing-trace-failures` has <5 examples and needs to be densified.
- The agent is pre-production and grounding tables exist.
- A compliance, regulated, or harmful-input slice is missing from production data.

## Do not use when

- ≥100 representative real traces exist for the failure mode — sample those via `analyzing-trace-failures` instead.
- No UC grounding tables, no schema, no SME — the rows would encode the LLM's guesses.
- The surface is not yet identified — run `databricks-eval-audit` first.
- The user only wants more data volume; volume without grid coverage degrades the eval set.
- The task is collecting production logs — that is `databricks:inference-tables`, not synthesis.

## Composes with

- mlflow:tracing — for the `synth_run_id` per-row provenance
- mlflow:genai-evaluate — downstream consumer of `synthetic_eval_v<n>`
- databricks:agents-deploy — Foundation Model endpoint resolution
- databricks:vector-search — retrieval grounding for RAG rows
- databricks:unity-catalog — governed storage for grounding tables and the output Delta table
- databricks:genie — schema and measure dictionary for Genie rows

## Output

Return:

1. The detected surface and the dimension grid used.
2. The grounding tables read and their row counts.
3. The fully-qualified output table name and row count.
4. A grid-coverage report: rows per (persona, scenario, difficulty, failure_target) cell.
5. The 10% audit results and which cells were regenerated.
6. The next skill: `curating-traces-into-datasets` to merge the audited rows into the canonical eval dataset, or `writing-mlflow-judges` if a failure-target cell now has ≥20 Pass and ≥20 Fail labels.

## Anti-Patterns

- Generating tuples and rows in one LLM call (produces happy-path repetition)
- Skipping the SME-confirmed 20 hand-drafted seed tuples
- No grounding tables — synthesizing from the model's prior
- Promoting unaudited rows directly to `split = 'golden'`
- Rows with neither `expected_response` nor `expected_facts`
- Using ROUGE or embedding similarity to score expected vs predicted on synthetic rows
- One holistic difficulty axis instead of difficulty x failure_target
- Synthetic adversarial prompts that no real persona would send
- Replacing real production traffic with synthesis once production exists
- Reusing the same Foundation Model for synthesis and for the LLM judge that will score the rows
- Storing the output as CSV in DBFS or Pandas in a notebook instead of a UC Delta table
- Ungrounded RAG rows whose `expected_retrieval_doc_ids` are not present in the Vector Search index

## Example prompts

- "Bootstrap an eval set for our Knowledge Assistant before launch — we have policy docs in UC but no traces."
- "Densify the `wrong_grouping` Genie failure cell; we only have 3 examples."
- "Generate adversarial Supervisor routing rows with two-sub-agent tasks."
- "We have OCR'd invoices in UC — synthesize Document Intelligence eval rows with layout-variance cells."
- "Add tool-calling rows where the required arg is missing or coerced."
