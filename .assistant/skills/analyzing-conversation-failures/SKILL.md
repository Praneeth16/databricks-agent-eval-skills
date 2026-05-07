---
name: analyzing-conversation-failures
description: >
  Runs error analysis on multi-turn Databricks agent sessions: samples MLflow
  conversations with ≥3 turns, renders each turn, marks the anchor turn where
  failure originated, and writes labels to a UC Delta table. Use when single
  turns pass but longer sessions degrade, or after memory/handoff changes. Do
  NOT use when traces are single-turn (use `analyzing-trace-failures`), the
  surface is unknown, or `session_id` is missing.
tier: lifecycle
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - databricks:review-app
  - databricks:inference-tables
  - databricks:unity-catalog
databricks_artifacts:
  - mlflow.search_traces
  - mlflow.entities.Trace
  - <catalog>.<schema>.labeled_conversations_v<n>
next_skills:
  - writing-mlflow-judges
  - setting-up-production-monitoring
  - evaluating-supervisor-agent
  - evaluating-tool-calling
---

# Analyzing Conversation Failures

Produce a multi-turn failure taxonomy from MLflow conversation traces and persist per-turn labels — including the **anchor turn** where the failure originated — to a governed UC Delta table that judge-writing, monitoring, and surface-specific skills can read.

This is the multi-turn analog of `analyzing-trace-failures`. Use that skill when each request is one turn; use this one when sessions span ≥3 turns and the failure mechanism involves state, memory, or handoff across turns.

## Overview

1. Confirm prerequisites: `session_id` (or `conversation_id`) present in span attributes; experiment ID known; surface known.
2. Group traces into sessions and sample ≥30 sessions of ≥3 turns using the strategy below.
3. Render each session turn-by-turn with retrieved context, tool calls, and assistant reply.
4. SME or analyst marks per-turn pass/fail and the **anchor turn** where the failure originated (not where it was first observed).
5. Apply the multi-turn taxonomy below; split or merge as labels conflict.
6. Stop when the last 10 sessions produce no new failure mode (≥30 sessions for taxonomy saturation; ≥50 per failure mode before downstream judges).
7. Write labels to `<catalog>.<schema>.labeled_conversations_v<n>` and route to the next skill via the failure-mode map.

## Prerequisites

- `mlflow.search_traces(experiment_ids=[...])` returns rows with `session_id` or `conversation_id` in span attributes (`trace.data.spans[*].attributes`). If absent, instrument the agent to emit it on its root span before sampling — the analysis cannot run on disjoint single-turn traces.
- Surface identified (RAG, Genie, Supervisor, tool-using, custom). If unknown, run `databricks-eval-audit` first.
- Unity Catalog catalog and schema with write access.
- A labeler identity (analyst username, or SME usernames if Review App is in use).

If the agent emits one trace per session containing all turns inside one root span, treat each child `CHAT_MODEL` span pair as a turn. If it emits one trace per turn, group by `session_id` attribute before rendering.

## Sampling

Target: **≥30 sessions** for taxonomy saturation; **≥50 sessions per dominant failure mode** before writing judges or calibrating.

Eligibility filter — apply before any strategy:

- Session length ≥3 turns (count `CHAT_MODEL` spans per `session_id`).
- Drop sessions with fewer than 2 user turns (single-shot interactions are the wrong surface for this skill).

Strategy mix — combine, do not pick one:

1. **Feedback-driven (oversample)** — Inference Table rows whose `databricks_request_id` matches a thumbs-down or guardrail flag, joined back to `session_id`. Take the entire session, not just the flagged turn.
2. **Long-session outliers** — sessions in the top 10% by turn count or total `execution_time_ms`. Multi-turn failures cluster here.
3. **Random over eligible sessions** — always include. Surfaces unknown unknowns the feedback signal misses.
4. **Handoff-bearing** — sessions whose spans include `supervisor_route` transitions or `mcp_tool_call` state writes. Required if the surface is Supervisor or tool-using.

Default mix for a fresh analysis: 12 feedback-driven + 8 long-session outliers + 8 random + 4 handoff-bearing (handoff bucket may be 0 for Knowledge Assistant).

```python
import mlflow
traces = mlflow.search_traces(experiment_ids=[exp_id], max_results=5000)
# session_id read from root span attribute
traces["session_id"] = traces["trace"].apply(
    lambda t: t.data.spans[0].attributes.get("session_id")
)
sessions = (traces.dropna(subset=["session_id"])
            .groupby("session_id")
            .filter(lambda g: len(g) >= 3))
```

## Turn-by-Turn Rendering

The SME marks the **anchor turn**: the earliest turn whose state or output, if changed, would have prevented the failure. Failures are usually observed several turns after the anchor.

For each session, render turns in order. Each turn block must show:

- `turn_index` (0-based, increments per user message).
- **User message** — the request that opened the turn.
- **Retrieved context** — full output of any `RETRIEVER` span in this turn (chunk IDs, scores, snippet text). Include even when empty.
- **Tool calls** — for each `TOOL` span in this turn: tool name, input arguments, output, status, retry count.
- **Assistant reply** — final `CHAT_MODEL` span output for this turn.
- **State carried in** — any session-state attribute on the root span at turn start (memory keys, slot values, supervisor child agent).

Reading order from `trace.data.spans`:

```python
turns = []
for span in trace.data.spans:
    if span.span_type == "CHAT_MODEL" and span.parent_id is None:
        turns.append({"turn_index": len(turns),
                      "user": span.inputs["messages"][-1],
                      "reply": span.outputs,
                      "retrieved": [s.outputs for s in trace.data.spans
                                    if s.span_type == "RETRIEVER"
                                    and s.start_time_ns >= span.start_time_ns
                                    and s.end_time_ns   <= span.end_time_ns],
                      "tools": [s for s in trace.data.spans
                                if s.span_type == "TOOL"
                                and s.start_time_ns >= span.start_time_ns
                                and s.end_time_ns   <= span.end_time_ns]})
```

The labeler records, per turn:

- `turn_verdict` — `pass` or `fail`.
- `failure_mode` — one taxonomy ID, NULL if pass.
- `anchor_turn` — the `turn_index` of the originating turn (may equal current turn or be earlier; never later).

A session may have multiple failing turns sharing one anchor turn. Record one row per turn; reuse the same `anchor_turn` value.

## Multi-Turn Failure Taxonomy

Use these IDs as the starting taxonomy. Add surface-specific IDs only when ≥3 sessions exhibit the same span+mechanism pattern not covered below.

| ID | Definition | Anchor signal |
|---|---|---|
| `state_drift` | Assistant's belief about user state diverges from facts established in earlier turns. | Earliest turn where the contradicting belief first appears in the reply or tool args. |
| `repeated_clarification` | Assistant re-asks for information the user already supplied in a prior turn. | Earliest turn where the supplied value was not persisted to session state. |
| `lost_context` | Assistant loses access to a prior-turn fact still needed (truncation, memory eviction, summary collapse). | Turn where the fact left the context window or summary buffer. |
| `wrong_handoff` | Supervisor routes to the wrong child agent, or fails to re-route after a child returns insufficient. | The `supervisor_route` turn where the wrong child was selected. |
| `premature_resolution` | Assistant declares the task complete while the user's goal remains unmet. | Turn that emitted the premature closing reply. |
| `partial_completion` | Multi-step task ends with some sub-goals satisfied and others silently dropped. | Earliest turn where a sub-goal was acknowledged but not scheduled. |
| `tool_state_leak` | Tool-call state from an earlier turn (cached args, stale handle, prior session) contaminates a later call. | Turn where the leaking state was written; failure observed later. |
| `abstain_when_should_answer` | Assistant abstains or escalates when prior-turn context contains a sufficient answer. | Turn where the abstention occurred; anchor is same turn unless triggered by upstream `lost_context`. |
| `answer_when_should_abstain` | Assistant answers despite session state lacking a required slot or authorization. | Turn where the missing slot/authz first should have triggered abstention. |

Each ID needs a card with: definition (above), span-level signal, 2-4 example `(session_id, anchor_turn)` tuples from the sample. Drop categories whose only members are stylistic.

## Labeling Schema

Write to `<catalog>.<schema>.labeled_conversations_v<n>`. One row per turn (not per session).

| Column | Type | Notes |
|---|---|---|
| `session_id` | STRING | from span attribute |
| `experiment_id` | STRING | parent experiment |
| `surface` | STRING | RAG / Genie / Supervisor / tool-using / custom |
| `turn_index` | INT | 0-based |
| `turn_verdict` | STRING | `pass` or `fail` |
| `failure_mode` | STRING | taxonomy ID, NULL if pass |
| `anchor_turn` | INT | originating turn index; equals `turn_index` for same-turn failures |
| `first_failure_span` | STRING | span name where failure manifested |
| `notes` | STRING | one-line, grounded in the rendered turn |
| `labeler_id` | STRING | Databricks username |
| `labeled_at` | TIMESTAMP | |
| `taxonomy_version` | INT | bump when categories change |

```python
spark.createDataFrame(rows).write.mode("overwrite").saveAsTable(
    "<catalog>.<schema>.labeled_conversations_v1"
)
```

Labeling surfaces, in preference order:

1. **Review App** — when SMEs are labeling. Create a labeling session via `mlflow.genai.labeling.create_labeling_session(name=..., assigned_users=[...], label_schemas=[...])` and render the per-turn block above as the assessment context. SME marks `turn_verdict`, `failure_mode`, `anchor_turn`.
2. **Notebook + UC table** — analyst labeling; maintain a Pandas DataFrame and write to UC Delta.
3. **Spreadsheet export** — only if neither above is available; re-import to UC immediately.

## Stopping Criteria

Stop when **the last 10 sessions produce no new failure mode** AND ≥30 sessions are labeled. For a downstream judge, continue until **≥50 sessions per dominant failure mode** are labeled across pass and fail (mix may be skewed; aim for ≥20 of each verdict per mode).

If saturation is not reached at 60 sessions, split by surface or by session-length bucket and run separate analyses.

## Prioritization

```python
from pyspark.sql import functions as F
df = spark.table("<catalog>.<schema>.labeled_conversations_v1")
(df.filter(F.col("turn_verdict") == "fail")
   .groupBy("failure_mode")
   .agg(F.countDistinct("session_id").alias("sessions"),
        F.count("*").alias("failing_turns"),
        F.avg(F.col("turn_index") - F.col("anchor_turn")).alias("avg_lag"))
   .orderBy(F.desc("sessions")).display())
```

`avg_lag` (mean turns between anchor and observation) tells the next skill how far back the judge or monitor must look. `lag = 0` failures need a per-turn judge; `lag > 1` failures need a session-window judge or a monitor on long sessions.

## Mapping Failure Modes to Next Skills

Route to at most two next skills per analysis. Pick the highest-volume mode and one secondary.

| Failure mode | Next skill | Rationale |
|---|---|---|
| `state_drift`, `lost_context` | `writing-mlflow-judges` (multi-turn coherence judge over rendered session) + `setting-up-production-monitoring` (alert on sessions exceeding turn-count threshold) | Coherence is judgable across turns; long sessions concentrate risk. |
| `repeated_clarification` | `writing-mlflow-judges` | Same-slot-asked-twice is a binary judge over the session. |
| `wrong_handoff` | `evaluating-supervisor-agent` | Routing correctness is the supervisor specialist's surface. |
| `tool_state_leak` | `evaluating-tool-calling` | Tool-call surface owns state hygiene across turns. |
| `premature_resolution`, `partial_completion` | `writing-mlflow-judges` | Goal-completion judge over final session state vs initial user goal. |
| `abstain_when_should_answer`, `answer_when_should_abstain` | `writing-mlflow-judges` + `setting-up-production-monitoring` | Abstention correctness is binary; production drift watch is required. |

## Use when

- Sessions span ≥3 turns and quality degrades with length.
- Thumbs-down feedback concentrates in conversations longer than N turns.
- Session memory, summary buffer, or supervisor handoff was added or changed.
- A single-turn analysis already exists (`analyzing-trace-failures`) and remaining failures are inter-turn.

## Do not use when

- Each request is one turn — use `analyzing-trace-failures`.
- The surface is unknown — run `databricks-eval-audit`.
- No `session_id` or `conversation_id` is recorded — instrument first.
- Failure modes are already labeled in `labeled_conversations_v<n>` and the agent has not changed — go directly to `writing-mlflow-judges` or the surface specialist.
- The user only wants platform mechanics — defer to `mlflow:tracing` and `databricks:unity-catalog`.

## Composes with

- mlflow:tracing — `mlflow.search_traces`, span types `CHAT_MODEL`, `RETRIEVER`, `TOOL`, span attributes carrying `session_id`
- mlflow:genai-evaluate — downstream consumption of labeled conversations in `mlflow.genai.evaluate`
- databricks:review-app — SME labeling surface with per-turn rendering
- databricks:inference-tables — production source for feedback-driven session sampling
- databricks:unity-catalog — governed storage for `labeled_conversations_v<n>`

## Output

Return:

1. Surface and experiment ID.
2. Sampling mix and final session count.
3. Taxonomy: category cards (ID, definition, span signal, example `(session_id, anchor_turn)` tuples).
4. Fully-qualified UC table name and row count.
5. Failure-mode counts and mean anchor-to-observation lag.
6. Recommended next skill (one) plus at most one secondary, drawn from the mapping table.

## Anti-Patterns

- Treating each turn as an independent trace; ignoring `session_id` grouping.
- Marking the failure on the turn it was observed instead of the anchor turn.
- Sampling sessions of length 1-2 and calling the result a multi-turn taxonomy.
- Reusing single-turn taxonomies (`hallucination`, `citation_unsupported`) without the multi-turn IDs above.
- Rendering only the final assistant reply to the SME; hiding retrieved context and tool calls.
- Counting raw turn-failure rate without `countDistinct(session_id)` — long sessions inflate counts.
- Storing labels as a notebook DataFrame or DBFS CSV instead of `labeled_conversations_v<n>`.
- Routing to `evaluating-supervisor-agent` for non-supervisor surfaces just because a handoff was observed.
- Writing a multi-turn judge before ≥50 sessions per failure mode are labeled.
- Treating one analysis pass as permanent; re-run after memory, summary, or handoff changes.

## Example prompts

- "Our Knowledge Assistant aces single questions but users complain it forgets context after turn 4 — analyze the conversations."
- "Build the labeled_conversations table the multi-turn coherence judge needs."
- "Thumbs-down rate doubled on sessions longer than 6 turns; sample and label."
- "We added a supervisor handoff last week — categorize the new multi-turn failures before we ship."
