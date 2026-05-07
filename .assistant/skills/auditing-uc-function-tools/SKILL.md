---
name: auditing-uc-function-tools
description: >
  Audits governance and surface fit of Unity Catalog function tools bound to a
  Databricks agent: inventory via `information_schema.routines`, schema quality,
  EXECUTE grants, span traceability, UC-vs-MCP-vs-custom fit. Writes
  `<catalog>.<schema>.uc_function_audit_v<n>`. Use when an agent binds UC
  functions and needs a governance + fit review. Do NOT use when auditing
  runtime call correctness, when the surface is dynamic/stateful/external, or
  when no UC functions are bound.
tier: subsystem
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - databricks:unity-catalog
  - databricks:agents-deploy
  - databricks:model-serving
  - databricks:inference-tables
databricks_artifacts:
  - system.information_schema.routines
  - uc-function-fqn
  - mlflow.models.set_signature
  - ai-gateway-permissions
  - <catalog>.<schema>.uc_function_audit_v<n>
next_skills:
  - evaluating-tool-calling
  - auditing-mcp-tooling
  - setting-up-production-monitoring
---

# Auditing UC Function Tools

Audit the Unity Catalog function tools an agent is bound to and write a per-function governance + appropriateness verdict to `<catalog>.<schema>.uc_function_audit_v<n>`. This skill covers tool surface design, not runtime call correctness.

## Overview

1. Build the declared-vs-callable inventory by joining the agent's bound tool list against `system.information_schema.routines`.
2. Score each function on parameter / return-shape quality from the routine signature and `mlflow.models.set_signature`-style binding.
3. Verify EXECUTE grants are least-privilege and that any SELECT grants on referenced tables are scoped.
4. Confirm spans carry `tool.namespace == "uc"` and `uc.function_fqn` for every UC call in sample traces.
5. Apply the appropriateness rule (structured / stable / low-cardinality / governed / SQL-expressible) per function — route off-fit surfaces to MCP or custom Python.
6. Tie each function version to the scorers and eval rows that depend on it.
7. MERGE per-function rows into `<catalog>.<schema>.uc_function_audit_v<n>` with the schema below.

## Prerequisites

- The agent's registered model declares its UC function tools by FQN (`<catalog>.<schema>.<function>`), bound via `mlflow.models.set_signature` or the agents SDK tool list.
- Read access to `system.information_schema.routines` and `system.information_schema.routine_privileges` in the workspace.
- ≥1 sample MLflow trace per function from `mlflow.search_traces` so span attributes are inspectable.
- A writable UC catalog/schema for the audit table.

## Decision Rule: UC vs MCP vs Custom Python

A surface is a fit for UC functions only when **all** apply:

- **Structured** — inputs and outputs are fixed columns/types, not free-form payloads.
- **Stable** — signature changes are rare and reviewable (UC function versioning).
- **Low-cardinality** — a small enumerable set of operations, not arbitrary tool generation.
- **Governed** — auditable through Unity Catalog grants and lineage.
- **SQL-expressible** — body is SQL or Python-on-Spark over UC tables, not external HTTP.

Routing:

- Dynamic / stateful / external (HTTP, OAuth, side effects, third-party SaaS) → `auditing-mcp-tooling`.
- Long-running, library-heavy, or non-SQL Python with no UC fit → custom Python tool.
- Otherwise → UC function.

## Audit Checklist

Each item is a **Check / Finding / Fix → next-skill** triplet. Record one row per function in the audit table; mark items `Cannot determine — gather X` when evidence is missing.

### 1. Inventory: declared vs callable

**Check:** Every FQN in the agent's bound tool list resolves in `system.information_schema.routines`, and no callable routine is silently shadowed by a stale binding.

```sql
SELECT r.routine_catalog || '.' || r.routine_schema || '.' || r.routine_name AS function_fqn,
       r.routine_definition_language, r.created, r.last_altered
FROM system.information_schema.routines r
WHERE r.routine_catalog || '.' || r.routine_schema || '.' || r.routine_name
      IN (:agent_bound_fqns);
```

**Finding if missing:** Bound FQN does not resolve — agent will fail at first call. **Fix:** Re-bind the correct FQN via `mlflow.models.set_signature`; re-deploy via `databricks:agents-deploy`. → `evaluating-tool-calling` for runtime regression.

**Finding if shadowed:** Callable routine exists but the agent binds a stale alias. **Fix:** Pin to versioned FQN; record version in the audit row. → `setting-up-production-monitoring` for drift alert wiring.

### 2. Schema quality

**Check:** Every parameter has a non-null type and a non-empty `COMMENT`; the return shape is a typed STRUCT or scalar (not generic STRING / VARIANT) unless justified.

```sql
SELECT p.specific_name, p.parameter_name, p.data_type, p.parameter_default, p.comment
FROM system.information_schema.parameters p
WHERE p.specific_catalog || '.' || p.specific_schema || '.' || p.specific_name IN (:fqns);
```

**Finding if descriptions missing or types are generic:** Model cannot discriminate between functions; tool selection degrades. **Fix:** Add `COMMENT` on each parameter; tighten return type to a named STRUCT. → `evaluating-tool-calling` to re-measure tool selection.

### 3. Permissions: least privilege

**Check:** EXECUTE on the function is granted only to the agent's service principal (or a narrow group). SELECT on referenced UC tables is granted only when the function body actually reads them.

```sql
SELECT grantee, privilege_type, routine_name
FROM system.information_schema.routine_privileges
WHERE routine_catalog || '.' || routine_schema || '.' || routine_name IN (:fqns);
```

**Finding if EXECUTE is `account users` or broad:** Any user can invoke via the agent surface. **Fix:** Scope EXECUTE to the agent SP; enforce via AI Gateway permissions on the serving endpoint. → `setting-up-production-monitoring` to alert on grant drift.

**Finding if SELECT scopes leak:** Function reads tables the agent has no business reading. **Fix:** Refactor function body to a narrower view; revoke direct SELECT.

### 4. Traceability

**Check:** Every UC call in sample traces emits a span with `tool.namespace == "uc"`, `uc.function_fqn`, and parameter values logged (subject to PII redaction).

```python
import mlflow
spans = [s for t in mlflow.search_traces(experiment_ids=[EXP], max_results=200)
         for s in t.data.spans
         if s.attributes.get("tool.namespace") == "uc"]
missing = [s for s in spans if not s.attributes.get("uc.function_fqn")]
```

**Finding if attributes missing:** UC calls invisible in trace search; can't slice metrics by function. **Fix:** Wrap binding so the tool adapter sets both attributes. → `evaluating-tool-calling` for span-grounded scoring.

### 5. Appropriateness

**Check:** Apply the decision rule above per function. Mark each as `uc_fit`, `should_be_mcp`, `should_be_custom`, or `borderline`.

**Finding if `should_be_mcp`:** Surface is dynamic/stateful/external; UC binding is a misuse. **Fix:** Migrate to MCP server. → `auditing-mcp-tooling`.

**Finding if `should_be_custom`:** Non-SQL Python with no UC fit; UC binding adds governance overhead with no benefit. **Fix:** Move to a custom tool registered with the agent.

### 6. Versioning

**Check:** Each function's `last_altered` is compared to the alter time of every scorer and eval-row that references it.

**Finding if function changed after the last calibration:** Calibrated TPR/TNR for any judge that depends on this tool's output is invalid; eval rows referencing the old signature are stale. **Fix:** Bump scorer version; re-curate affected eval rows. → `evaluating-tool-calling` to re-score; `setting-up-production-monitoring` to re-baseline.

## Audit Output Table

Write one row per function to `<catalog>.<schema>.uc_function_audit_v<n>`:

| column                | type    | meaning                                                                 |
|-----------------------|---------|-------------------------------------------------------------------------|
| `function_fqn`        | STRING  | `<catalog>.<schema>.<function>`                                         |
| `interface_quality`   | STRING  | `pass` / `fail` — params typed and described, return shape concrete     |
| `permissions_ok`      | BOOLEAN | EXECUTE scoped to agent SP; SELECT grants minimal                       |
| `traceability_ok`     | BOOLEAN | spans carry `tool.namespace == "uc"` and `uc.function_fqn`              |
| `appropriateness`     | STRING  | `uc_fit` / `should_be_mcp` / `should_be_custom` / `borderline`          |
| `findings`            | ARRAY<STRING> | one-line findings keyed to the checklist sections                  |
| `function_version`    | STRING  | `last_altered` timestamp or hash                                        |
| `affected_scorers`    | ARRAY<STRING> | scorer names whose calibration depends on this function            |
| `affected_eval_rows`  | BIGINT  | count of rows in `<catalog>.<schema>.eval_dataset_v<n>` referencing it  |
| `audited_at`          | TIMESTAMP | run time                                                              |

```sql
MERGE INTO main.agent_audit.uc_function_audit_v1 AS tgt
USING (SELECT * FROM :findings_df) AS src
ON tgt.function_fqn = src.function_fqn AND tgt.function_version = src.function_version
WHEN MATCHED THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *;
```

## Composes with

- mlflow:tracing — span attributes for UC calls
- mlflow:genai-evaluate — re-scoring after signature changes
- databricks:unity-catalog — `information_schema.routines`, grants, lineage
- databricks:agents-deploy — tool binding via `mlflow.models.set_signature`
- databricks:model-serving — AI Gateway permissions
- databricks:inference-tables — production span sampling

## Use when

- An agent's registered model binds ≥1 UC function tool and a release / governance review is needed.
- Tool selection regressed after a UC function signature change.
- Reviewing whether a proposed integration belongs on UC, MCP, or custom Python.
- Permissions or grant drift on UC functions is suspected.

## Do not use when

- Auditing runtime tool-call correctness (parameter values, retries, grounding) — use `evaluating-tool-calling`.
- Surface is dynamic / stateful / external (HTTP, OAuth, third-party SaaS) — use `auditing-mcp-tooling`.
- The agent binds no UC functions.
- Only platform UC mechanics are in question — defer to `databricks:unity-catalog`.

## Output

Return:

1. The `information_schema.routines` and `routine_privileges` queries with `:agent_bound_fqns` filled.
2. A per-function findings list keyed to the six checklist sections.
3. The MERGE statement populating `<catalog>.<schema>.uc_function_audit_v<n>`.
4. A routing list: which functions stay on UC, which go to MCP, which go to custom Python.
5. Affected-scorer / affected-eval-row counts for every function whose `last_altered` is newer than the latest calibration.

## Anti-Patterns

- Auditing runtime tool-call correctness here instead of in `evaluating-tool-calling`
- Recommending UC functions for dynamic / external / stateful surfaces
- Treating generic STRING return shapes as acceptable when a STRUCT would discriminate
- Granting EXECUTE to `account users` or workspace-wide groups
- Skipping the `tool.namespace == "uc"` and `uc.function_fqn` span check
- Binding unversioned FQNs and skipping re-calibration after `last_altered` changes
- Re-deriving TPR/TNR here instead of reading from the calibration table
- Writing audit rows to a non-UC table or omitting `function_version`
- Failing to count affected scorers and eval rows when a signature changed
- Routing every governance issue to `auditing-mcp-tooling` regardless of surface fit

## Example prompts

- "Audit the UC function tools bound to our claims-triage agent before release."
- "Should `main.support.create_ticket` stay on UC or move to MCP?"
- "List UC functions whose signatures changed after the last judge calibration."
- "Generate the `uc_function_audit_v1` MERGE for our currently bound tools."
- "Which UC functions have EXECUTE granted to `account users`?"
