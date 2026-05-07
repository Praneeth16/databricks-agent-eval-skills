---
name: auditing-mcp-tooling
description: >
  Audits governance and interface quality of MCP servers wired into a
  Databricks agent — tool-surface inventory, schemas, OAuth scope minimality,
  timeouts, retries, unreachable-server fallback, MLflow span coverage, UC
  registration — writing findings to `<catalog>.<schema>.mcp_audit_v<n>`.
  Use when the question is governance or interface fitness of MCP
  dependencies. Do NOT use when the question is runtime tool-call accuracy
  (selection, parameters, grounding) — route to `evaluating-tool-calling`.
tier: subsystem
composes_with:
  - mlflow:tracing
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:unity-catalog
  - databricks:model-serving
  - databricks:asset-bundles
databricks_artifacts:
  - mlflow.search_traces
  - <catalog>.<schema>.mcp_audit_v<n>
  - WorkspaceClient.serving_endpoints
next_skills:
  - evaluating-tool-calling
  - auditing-uc-function-tools
  - setting-up-production-monitoring
---

# Auditing MCP Tooling

Audit the governance and interface quality of every MCP server an agent depends on, and write the findings to a UC Delta table that downstream skills consume.

## Overview

1. Enumerate every MCP server the agent is wired to (Databricks Managed MCP and external).
2. Pull the declared tool surface from each server's `tools/list` response.
3. Run seven checks (surface, schema, permissions, timeout/retry, fallback, observability, governance).
4. Write one row per `(server_url, tool_name)` to `<catalog>.<schema>.mcp_audit_v<n>`.
5. Recommend at most three next skills based on the failing checks.

## Prerequisites

- An agent deployment whose serving endpoint config or agent code references MCP server URLs.
- MLflow tracing enabled — span `tool.namespace == "mcp"` rows must exist for the agent under audit.
- Read access to the agent's Databricks app or principal so `WorkspaceClient().serving_endpoints.get(...)` returns environment vars and OAuth scopes.
- A UC catalog and schema where the audit table can be written.

If MLflow spans for MCP calls are missing, stop the audit and surface that as Finding 6.1 — the rest of the audit cannot be grounded.

## Audit Table Schema

Write one row per `(server_url, tool_name)` to `<catalog>.<schema>.mcp_audit_v<n>`:

```
server_url        STRING   -- canonical URL of the MCP server
tool_name         STRING   -- name from tools/list
schema_quality    STRING   -- pass | partial | fail
permissions_ok    BOOLEAN  -- least-privilege satisfied
timeout_ms        INT      -- declared client timeout, NULL if absent
fallback_present  BOOLEAN  -- agent has a fallback when server is unreachable
last_seen_at      TIMESTAMP-- most recent MLflow span observed
findings          ARRAY<STRING> -- short codes, e.g. ["schema.missing-required", "perm.over-scope"]
```

Stamp each row with the audit run's MLflow `run_id` and tag the run via `mlflow.set_tag("mcp_audit_table", "<catalog>.<schema>.mcp_audit_v<n>")` so the table is reproducible.

## Audit Checks

For each check: inspect actual artifacts. Record a finding only when the problem exists. If evidence is unavailable, mark the cell `Cannot determine — gather X` and do not invent a verdict.

### 1. Tool surface inventory (declared vs called)

**Check:** Does every tool the agent calls in MLflow spans appear in the server's `tools/list` response, and vice-versa?

Compare the set of `mcp.tool_name` values in `mlflow.search_traces(filter_string="attributes.tool.namespace = 'mcp'")` against the live `tools/list` response from each `mcp.server_url`.

**Finding if missing:** Tools the agent calls but the server no longer declares — undeclared shadow tools, likely to break silently. Tools declared but never called — dead surface inflating the prompt context. Fix → enforce that the agent's tool list is built from `tools/list` at startup, not hard-coded → `evaluating-tool-calling`.

### 2. Schema completeness

**Check:** Does each tool's declared JSON Schema name every required argument, type each argument, and provide a non-empty `description` for the tool and every parameter?

Pull `inputSchema` from `tools/list`. Flag tools with: missing `required` array, parameters typed `any` or untyped, parameter descriptions shorter than 10 characters, no examples for non-trivial enums.

**Finding if incomplete:** Vague schemas force the LLM to guess parameters. Mark `schema_quality = fail` (any required missing) or `partial` (description gaps only). Fix → fill schemas at the MCP server, not in the agent prompt → `evaluating-tool-calling`.

### 3. Permissions and scope minimality

**Check:** Does the Databricks app or service principal hosting the agent hold only the OAuth scopes and AI Gateway routes the declared tools require?

Read scopes from `WorkspaceClient().serving_endpoints.get(name).config.environment_vars` and the app's principal grants. Cross-reference with the tools each server actually exposes.

**Finding if over-scoped:** Principal can call tools the agent never uses, or holds workspace-wide grants where a single catalog suffices. Set `permissions_ok = false`. Fix → strip unused scopes, narrow grants to the smallest UC object the tools touch → `auditing-uc-function-tools` if any of those tools are actually structured retrieval that should run as UC functions instead.

### 4. Timeout and retry policy

**Check:** Does the agent set a finite client timeout per MCP call and a bounded retry policy?

Inspect the agent code or framework config for the MCP client. Record `timeout_ms`. Flag missing timeouts, timeouts above 60_000 ms for synchronous user-facing agents, unbounded or infinite retries, retries on non-idempotent tools.

**Finding if missing or unbounded:** A wedged MCP server can hang the agent. Set `timeout_ms` and a small retry budget (≤2) only for idempotent tools. Fix → configure timeouts at the MCP client → `evaluating-tool-calling` for retry-behavior eval cases.

### 5. Fallback when MCP server unreachable

**Check:** Does the agent degrade gracefully when an MCP server returns 5xx or times out?

Look for: a try/except around the MCP client that returns a structured "tool unavailable" message to the LLM, an alternative tool registered for the same intent, or a documented refusal path.

**Finding if absent:** Server outage produces opaque agent failures. Set `fallback_present = false`. Fix → add a structured error path the LLM can read; route any retry-loop or wrong-fallback behavior to `evaluating-tool-calling`.

### 6. Observability — MCP calls in MLflow spans

**Check:** Does every MCP call emit an MLflow span with `tool.namespace == "mcp"`, `mcp.server_url`, and `mcp.tool_name` set, and are tool errors surfaced as span status `ERROR`?

Sample 50 traces with `mlflow.search_traces` and count spans whose attributes carry the three keys. Flag ratios below 100% as instrumentation gaps.

**Finding if instrumented poorly:** Audit cannot ground in evidence and production monitoring is blind. Fix → wrap the MCP client with `mlflow.start_span` and set the three required attributes → `setting-up-production-monitoring` for monitor wiring on the inference table.

### 7. Governance — UC registration, owner, on-call, versioning

**Check:** Is each server registered in Unity Catalog with an owner, on-call rotation, and a pinned version?

Look for: a UC entry under `<catalog>.<schema>.mcp_servers`, an owner principal, a paging address or rotation handle in the entry, a pinned server version in the agent config (not `latest`).

**Finding if absent:** Unowned MCP dependencies become production risks no one fixes. Fix → register the server in UC, name an owner and rotation, pin the version in the agent's Databricks Asset Bundle. External (non-Databricks) MCP servers must additionally have a documented data-egress review.

## Composes with

- mlflow:tracing — span schema for `tool.namespace`, `mcp.server_url`, `mcp.tool_name`
- mlflow:scorers — only for instrumentation-gap scorers; runtime tool-call scorers belong to `evaluating-tool-calling`
- databricks:agents-deploy — endpoint config and principal scope inspection
- databricks:unity-catalog — `mcp_audit_v<n>` and `mcp_servers` registration tables
- databricks:model-serving — `serving_endpoints.get` for environment vars
- databricks:asset-bundles — pinned server versions in the deployable bundle

## Use when

- An agent's serving config references a Databricks Managed MCP server or external MCP URL.
- Preparing a release review for an MCP-enabled agent.
- An MCP server outage caused an opaque production failure.
- Security or platform owners ask for an MCP dependency inventory.

## Do not use when

- The question is runtime tool-call quality (selection, parameters, retries actually exercised, grounding) — route to `evaluating-tool-calling`. This skill audits the *interface and governance*, not the agent's behavior on it.
- The tool surface is Unity Catalog functions, not MCP — route to `auditing-uc-function-tools`.
- Production monitoring is the actual ask — route to `setting-up-production-monitoring`.

## Output

Header:

```
MCP servers audited: <count>
Tools audited: <count>
Critical findings: <count>
Audit table: <catalog>.<schema>.mcp_audit_v<n> (run_id: <mlflow_run_id>)
```

Then findings, grouped by check (1–7), each as:

```
### <check title>
Status: <Problem exists | OK | Cannot determine>
Evidence: <span attribute | UC row | endpoint config field>
Fix: <concrete action> → <next-skill>
```

End with up to three `Recommended next skills`, each with a one-line reason.

## Anti-Patterns

- Auditing MCP runtime correctness (tool selection, parameter values, grounding) here instead of routing to `evaluating-tool-calling`.
- Treating absence of `tool.namespace = "mcp"` spans as "no MCP usage" instead of an instrumentation gap.
- Recording `permissions_ok = true` without inspecting the principal's actual OAuth scopes.
- Accepting `latest` as a pinned server version.
- Hard-coding the agent's tool list instead of building from `tools/list` at startup.
- Skipping the audit table write — downstream skills consume `mcp_audit_v<n>`, not the report prose.
- Bundling external MCP servers without a documented data-egress review.

## Example prompts

- "Audit our MCP tools before next week's release."
- "Inventory every MCP server this agent depends on and tell me which ones lack an owner."
- "Our agent hangs when one MCP server is down — is the timeout and fallback policy sane?"
