# Issues — codex adversarial review

Source: two rounds of `codex exec` adversarial review against `meta-skill.md`, `docs/SKILL_AUTHORING_STANDARD.md`, `skills_manifest.json`, and ~10 skill files.
Date: 2026-05-08.
Validator state at time of review: `validate_skill_repo.py` reports 0 issues across 20 skills.

---

## Top-level verdict

**Round 1 (before remediation):** Would NOT trust autonomous use. Three Kill verdicts. Validator catches schema drift, not content quality.

**Round 2 (after Phase A + B remediation):** Still would NOT trust autonomous use. Sibling-ref class fixed. Remaining problem: skills emit code that *parses* but does not match MLflow runtime contracts.

> Single biggest remaining risk (codex, verbatim):
> "The repo still confuses parseable snippets with MLflow-runtime-valid scorer/eval contracts, so an agent will confidently emit code that looks clean, passes the repo validator, and fails at first real execution."

## Per-skill verdict matrix

| Skill | Round 1 | Round 2 | Movement |
|-------|---------|---------|----------|
| `databricks-eval-audit` | Kill | Refine | improved |
| `evaluating-supervisor-agent` | Refine | Refine | unchanged |
| `evaluating-tool-calling` | Refine | Kill | regressed |
| `writing-mlflow-judges` | Kill | Kill | unchanged |
| `calibrating-judges-with-human-feedback` | Kill | Kill | unchanged |
| `defining-release-gates` | Refine | Kill | regressed |
| `evaluating-knowledge-assistant` | Refine | Refine | unchanged |

Round 2 regressions came from closer inspection finding new bugs, not from new edits.

---

## Phase A + B fixes already applied

These fixed Round-1 findings and are not on the open issue list:

1. **Fake sibling IDs in `databricks-eval-audit` body** replaced with real folder names (`error-analysis-traces`→`analyzing-trace-failures`, etc.).
2. **Validator extensions:**
   - sibling-ref check: backticked tokens matching skill prefixes must resolve to a folder
   - python-block compile check: `ast.parse` on every fenced ```python```
   - undefined-call check: union of fenced blocks walked via `ast`; unknown function calls flagged
3. **Helpers defined inline** (`load_examples`, `parse_verdict`, `_judge`, `_call_judge`, `_retriever_output`, `_parent_is_supervisor`, `_max_alternation`).
4. **Imports added** where missing (`mlflow.entities.Feedback`, `mlflow.genai.scorers.scorer`, `pyspark.sql.functions.expr/row_number/count`, `pyspark.sql.window.Window`).
5. **Deprecated APIs partially swapped:**
   - `databricks.agents.review_app.create_review_instructions(...)` → `mlflow.genai.labeling.create_labeling_session(...)`
   - `databricks.agents.review_app.get_review_instructions()` → `mlflow.genai.labeling.list_labeling_sessions()`
   - `mlflow.update_run({"tags": ...})` → `mlflow.set_tags(...)`
   - `mlflow.update_run(metrics=...)` → `mlflow.log_metrics(...)`
   - `mlflow.update_run(run_id, status="FINISHED")` retained (legitimate API)

Round-2 findings show some of step 5 used **wrong target API names** — see issue #2/#3/#4 below.

---

## Open issues — Round 2

### Issue 1 — Scorer signature contract is invented, not canonical

**Severity:** Critical
**Affected:** `writing-mlflow-judges`, `evaluating-tool-calling`, `evaluating-knowledge-assistant`, `evaluating-document-intelligence`, `debugging-rag-retrieval`, `evaluating-supervisor-agent`

MLflow custom scorers per current docs accept only the canonical args: `inputs`, `outputs`, `expectations`, `trace`. Skills invent custom args:

- `writing-mlflow-judges/SKILL.md:133` — `def citation_support(inputs, outputs, retrieved_context)` — `retrieved_context` is not canonical.
- `evaluating-knowledge-assistant/SKILL.md:107-131` — `def staleness_floor(trace, freshness_table)` — `freshness_table` is not canonical; comment at `:170` ("closure or pre-bound dict") papers over the issue.
- `evaluating-document-intelligence/SKILL.md` — `def field_canonicalised_match(extracted, gold, canonicaliser)` — none of these names match canonical args.
- `evaluating-tool-calling/SKILL.md:271` — invents `retrieved_context`-style arg.

**Fix shape:** rewrite scorers to read everything via `inputs`, `outputs`, `expectations`, or `trace`. Move external data (freshness table, canonicaliser dict) into module-level globals or `expectations` columns.

### Issue 2 — `mlflow.genai.labeling.*` namespace is wrong

**Severity:** High
**Affected:** `databricks-eval-audit`, `analyzing-trace-failures`, `analyzing-conversation-failures`, `calibrating-judges-with-human-feedback`

Current MLflow docs do not put labeling under `mlflow.genai.labeling`:

- `databricks-eval-audit/SKILL.md:147` — `mlflow.genai.labeling.list_labeling_sessions()` should be `mlflow.genai.get_labeling_sessions()`.
- `analyzing-trace-failures/SKILL.md:141`, `analyzing-conversation-failures/SKILL.md:168` — `mlflow.genai.labeling.create_labeling_session(...)` should be `mlflow.genai.create_labeling_session(...)`.
- `calibrating-judges-with-human-feedback/SKILL.md:53-72` — still uses `databricks.agents.review_app` shape; should be `mlflow.genai.create_labeling_session` / `mlflow.genai.get_review_app` / `mlflow.genai.get_labeling_sessions`.

**Fix shape:** sed across affected files. Verify against MLflow 3.x docs before applying.

### Issue 3 — `mlflow.set_registered_model_alias` does not exist as top-level

**Severity:** High
**Affected:** `defining-release-gates`

- `defining-release-gates/SKILL.md:32, :41, :154, :234` — `mlflow.set_registered_model_alias(...)` should be `MlflowClient().set_registered_model_alias(...)`.

**Fix shape:** replace top-level calls with `MlflowClient()` instance method. Frontmatter `databricks_artifacts` already lists `mlflow.set_registered_model_alias` — update accordingly.

### Issue 4 — Trace scorers cannot run on static datasets

**Severity:** High
**Affected:** `evaluating-supervisor-agent`, `evaluating-tool-calling`, `calibrating-judges-with-human-feedback`

MLflow docs explicitly state `trace`-arg scorers do not work on pandas / static datasets — they require active traces.

- `evaluating-supervisor-agent/SKILL.md:175-177, :216` — trace-arg scorers; `:274-275` claims they run against a gold table plus labeled traces. Mixed mode breaks unless rows carry traces.
- `evaluating-tool-calling/SKILL.md:118-149, :172, :190` — same pattern.
- `calibrating-judges-with-human-feedback/SKILL.md:114-121` — converts test rows to pandas; judge scorers depending on `trace` will break.

**Fix shape:** split skills into two execution modes — "live trace" (use `mlflow.search_traces` + `mlflow.genai.evaluate(model=...)`) vs "static dataset" (no trace scorers). Document which scorers each skill ships and which mode they support.

### Issue 5 — Eval dataset flat-column schema vs scorer `inputs[...]` reads

**Severity:** High
**Affected:** `evaluating-tool-calling`, `evaluating-supervisor-agent`, `evaluating-knowledge-assistant`

Skills define eval Delta tables with flat columns (`query`, `expected_route`, `expected_tool`) but scorer code reads from `inputs["query"]`, `inputs["expected_route"]`. MLflow expects each row to provide an `inputs` struct (and optionally `expectations`, `outputs`).

- `evaluating-tool-calling/SKILL.md:74-83` flat schema; `:118-149, :172, :190, :272-288` reads `inputs[...]`.
- `evaluating-supervisor-agent/SKILL.md:80-89` flat schema; `:118, :179, :182` reads `inputs[...]`.
- `evaluating-knowledge-assistant/SKILL.md:72-85` flat schema; later scorers expect struct.

**Fix shape:** declare canonical eval-table schema as struct columns: `inputs STRUCT<query STRING, ...>`, `expectations STRUCT<expected_route STRING, ...>`. Or document a transform layer between flat Delta and `mlflow.genai.evaluate(data=...)` input.

### Issue 6 — Calibrate split is deterministic by `trace_id`

**Severity:** Medium (introduced by Phase A+B remediation)
**Affected:** `calibrating-judges-with-human-feedback`

`calibrating-judges-with-human-feedback/SKILL.md:93-104` sorts by `trace_id` and partitions deterministically. This makes train/dev/test reproducible but introduces ordering bias — adjacent `trace_id`s share characteristics (same time window, same workspace tenant).

**Fix shape:** use `F.rand(seed=...)` ordering inside the partition window for stratified random split, with seed pinned in the skill output for reproducibility.

### Issue 7 — Notebook-bound helpers and unsafe data access patterns

**Severity:** Medium
**Affected:** `writing-mlflow-judges`, `evaluating-tool-calling`, `debugging-rag-retrieval`

Helpers shipped in code blocks assume Databricks notebook context and use unsafe patterns:

- `load_examples()` calls `spark.table(...).collect()` unbounded — fine for a 50-row few-shot table, breaks if the table grows.
- Returns are joined on a magical `rendered` column not declared in any schema definition.
- `parse_verdict()` calls `json.loads()` directly on LLM output without robust extraction (real LLM output often contains markdown fences around JSON).

**Fix shape:** declare the few-shot table schema explicitly in `curating-traces-into-datasets` (`request_id`, `inputs_json`, `verdict`, `critique`, `split`). Add explicit `rendered` field or render-on-read. Replace `json.loads` with a strict-extract helper that handles fenced output.

### Issue 8 — Wisdom-prose creep still present, audit still checklist-heavy

**Severity:** Low–Medium
**Affected:** `databricks-eval-audit`, `writing-mlflow-judges`, `evaluating-knowledge-assistant`

Examples flagged by codex:
- `databricks-eval-audit/SKILL.md:103,109,121,129,135,141,155,161,169,175,189,203,217,223` — checklist prose where directives + concrete API would be tighter.
- `writing-mlflow-judges/SKILL.md:81-82,152-153,173-174` — narrative around code blocks.
- `evaluating-knowledge-assistant/SKILL.md:151-152` — policy prose.

**Fix shape:** convert each flagged paragraph into a one-line directive plus optional one-line "Why:" if a constraint is hidden. Validator already bans some wisdom phrases — extend ban list with detected patterns.

### Issue 9 — Sibling overlap unresolved by `Do not use when`

**Severity:** Low–Medium
**Affected:** `evaluating-supervisor-agent` ↔ `evaluating-tool-calling`, `evaluating-knowledge-assistant` ↔ `debugging-rag-retrieval` ↔ `writing-mlflow-judges`

`Do not use when` sections name siblings but do not give a decisive predicate. Two skills can both legitimately apply for the same trace.

- `evaluating-supervisor-agent/SKILL.md:50,247-248` and `evaluating-tool-calling/SKILL.md:317,330` both claim tool-runtime failures inside routed systems.
- `evaluating-knowledge-assistant/SKILL.md:144-146` overlaps with `debugging-rag-retrieval` and `writing-mlflow-judges`.

**Fix shape:** rewrite each `## Do not use when` as an explicit predicate ("if the failure stems from … route to X; else stay here") rather than narrative.

### Issue 10 — No version pinning for the upstream API surface

**Severity:** Medium
**Affected:** all skills + `skills_manifest.json`

Codex repeatedly flags "no version pinning". Skills name MLflow / databricks-agents APIs without naming a minimum version, so they will silently rot when upstream renames.

**Fix shape:** add top-level `min_upstream_versions: { mlflow: ">=3.x", databricks_agents: ">=Y" }` in `skills_manifest.json`. Validator extension to fail if a skill's `composes_with` upstream IDs lack pinned versions in the registry.

### Issue 11 — Cost scorer in `evaluating-supervisor-agent` deferred to a sibling

**Severity:** Low
**Affected:** `evaluating-supervisor-agent`

`SKILL.md:188-216` references a cost scorer but defers the implementation to `evaluating-latency-cost`. Codex calls this "fake-runtime friendly". Either inline the cost calculation or make the dependency explicit and runnable end-to-end.

### Issue 12 — `_parent_is_supervisor` is O(n²) over span list

**Severity:** Low
**Affected:** `evaluating-supervisor-agent`

`SKILL.md:161-167` does a linear scan per child span call. For a 1000-span trace this is 1M comparisons. Should index `span_id → span` once.

---

## Suggested fix phases (not yet executed)

### Phase C-quick — API names + split bug

Fixes issues #2, #3, #6. ~15 min, sed + small edits.

### Phase C-deep — scorer contract canonicalization

Fixes issue #1, #4, #5, #7. ~60–90 min, batch subagents per skill. Requires:
- a canonical eval-table schema convention documented in `curating-traces-into-datasets`
- a refactor pattern: `inputs[...] / expectations[...] / outputs[...]` only
- mode declaration per skill: live-trace vs static-dataset
- explicit few-shot table schema with rendered column

### Phase C-validator — enforce scorer signatures

New validator rule: any `@scorer`-decorated function in a fenced block must have args drawn from `{inputs, outputs, expectations, trace}` only. Catches future drift even if Phase C-deep is incomplete.

### Phase C-polish — wisdom prose + sibling overlap

Fixes issue #8, #9. ~30 min. Likely needs another codex round to confirm.

### Phase C-versioning

Fixes issue #10. ~20 min — add registry to manifest, extend validator.

### Phase D — execution gate

Per codex's headline recommendation: every fenced code block must execute against a pinned MLflow/Databricks version in CI. Implies Docker image + `mlflow.genai.evaluate` smoke test per skill. Out of scope for this round; tracked as future work.

---

## What the validator catches today vs what it misses

| Catches | Misses |
|---------|--------|
| Frontmatter schema | Scorer signature shape (issue #1) |
| Manifest ↔ frontmatter equality | API names that exist but don't match docs (#2, #3) |
| `## Use when` / `## Do not use when` / `## Anti-Patterns` present | Trace-vs-static dataset mode mismatch (#4) |
| Anti-pattern bullets ≤200 chars | Eval-table column shape (#5) |
| Banned wisdom phrases (small list) | Random vs deterministic split (#6) |
| Python block syntax (`ast.parse`) | Helper safety / production-readiness (#7) |
| Undefined function calls in python blocks | Wisdom-prose creep beyond banned list (#8) |
| Backticked sibling refs resolve to folder | Sibling overlap (#9) |
| ≤500 lines per file | Upstream version pinning (#10) |
| | Cross-skill dependency completeness (#11) |
| | Algorithmic complexity in helpers (#12) |

---

## Open question

Codex's headline judgement is: schema-valid Markdown ≠ operational reliability. Without a code-execution CI gate, every fix is best-effort. The biggest leverage move beyond Phase C is wiring up an executable smoke test per skill against a pinned MLflow + databricks-agents image. That is the only way the repo can claim autonomous-trust.
