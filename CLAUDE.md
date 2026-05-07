# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repo purpose

Standalone skill repository for evaluating Databricks AI agents and Agent Bricks workflows. **Not a runtime library** — it ships authored Markdown skills (`SKILL.md` files) consumed by Databricks Genie Code or Claude Code style agent runtimes.

This repo is an **overlay** that composes with — and must not duplicate — upstream Databricks / AI Dev Kit skills and MLflow skills. It owns evaluation strategy, routing, domain patterns, failure taxonomy, and release policy. It does **not** own platform implementation details (defer to Databricks/AI Dev Kit) or MLflow API code (defer to MLflow skills).

## Common commands

```bash
# Validate every skill folder (frontmatter, name match, description length, required sections)
python scripts/validate_skill_repo.py

# Print all skills with their descriptions
python scripts/list_skills.py

# Build a distributable zip alongside the repo
python scripts/package_repo.py
```

There is no build step, no test runner, no linter beyond `validate_skill_repo.py`. Run validation before committing any skill change.

## Skill structure (enforced by validator)

Authoring rules live in [`/meta-skill.md`](./meta-skill.md). Repo-specific policy in [`docs/SKILL_AUTHORING_STANDARD.md`](./docs/SKILL_AUTHORING_STANDARD.md). Read both before editing skills.

Every skill lives at `.assistant/skills/{skill-name}/SKILL.md`. Frontmatter requires: `name`, `description` (must contain "Use when" and "Do NOT use when", 80-500 chars), `tier` (one of `meta` / `surface` / `subsystem` / `lifecycle`), `composes_with` (upstream skill IDs from `composes_with_registry`), `databricks_artifacts` (concrete primitives — required for non-meta skills), `next_skills` (must resolve to existing skill folders).

Required sections: `## Overview`, `## Use when`, `## Do not use when`, `## Anti-Patterns` (one-liner bullets, ≤200 chars each). File capped at 500 lines.

`skills_manifest.json` is the topology source of truth. Validator enforces equality between manifest entry and SKILL.md frontmatter for every field. Manifest also holds `composes_with_registry` (allowed upstream IDs).

## Architecture: meta-routing + specialized skills

The skill set is organized as a **router → specialists → cross-cutting concerns** topology, not a flat library:

1. **Entry point — `databricks-eval-audit`** is the meta-skill (tier `meta`). Broad questions ("how do I evaluate this Agent Bricks workflow?") hit it first. It detects the agent surface from the registered model / endpoint / trace spans, runs seven diagnostic areas (error analysis, scorer design, judge calibration, human review, eval datasets, production monitoring, pipeline hygiene), and routes to ≤4 specialists.

2. **Surface specialists** (tier `surface`) — one per agent surface: `evaluating-custom-agents`, `evaluating-knowledge-assistant`, `evaluating-supervisor-agent`, `evaluating-genie-spaces`, `evaluating-document-intelligence`.

3. **Subsystem specialists** (tier `subsystem`) — `evaluating-vector-search-quality`, `debugging-rag-retrieval`, `evaluating-tool-calling`, `auditing-mcp-tooling`, `auditing-uc-function-tools`.

4. **Lifecycle skills** (tier `lifecycle`) — `curating-traces-into-datasets`, `synthesizing-agent-eval-data`, `writing-mlflow-judges`, `calibrating-judges-with-human-feedback`, `analyzing-trace-failures`, `analyzing-conversation-failures`, `evaluating-latency-cost`, `setting-up-production-monitoring`, `defining-release-gates`.

The routing decision tree lives inside `databricks-eval-audit/SKILL.md`. The topology source of truth is `skills_manifest.json` (tier, composes_with, databricks_artifacts, next_skills). When adding/renaming a specialist, update the manifest and add a case to `tests/golden_prompts/routing_cases.yaml`.

## What belongs here vs upstream

Before authoring content, decide whether it is in scope:

- **In scope:** evaluation design, when/why to apply a metric, failure taxonomies, domain release-gate patterns, SME calibration policy, routing logic.
- **Out of scope (defer to upstream):** Databricks platform setup, exact MLflow API calls, scorer/judge code, trace querying snippets. Reference upstream skills by name; do not inline their content. See `docs/IMPLEMENTATION_NOTES.md` and the "Non-goals" in `README.md`.

A skill that reads like a Databricks how-to or MLflow code sample is a smell — collapse it into routing prose plus a pointer.

## Tests

`tests/` is data-only — no executable test runner. It contains:

- `golden_prompts/routing_cases.yaml` — broad user prompts → expected routed skills, used to spot-check the router.
- `fixtures/*.json` — canonical agent scenarios for exercising specialist skills.
- `scorecards/skill_quality_rubric.md` — rubric for judging skill output quality.

Testing methodology lives in `docs/TESTING_PLAYBOOK.md`. There is no CI; tests are evaluated by running an agent against the prompts and scoring with the rubric.

## Reference docs

- `docs/SKILL_AUTHORING_STANDARD.md` — naming, frontmatter, required sections.
- `docs/SKILL_CATALOG.md` — human-readable catalog.
- `docs/DOMAIN_EVAL_STRATEGIES.md` — per-domain (RAG, tool-calling, Genie, etc.) evaluation strategies.
- `docs/DOS_AND_DONTS.md` — repo-wide authoring rules.
- `docs/REFERENCES.md` — upstream skill and MLflow doc pointers.
- `examples/` — example user requests and domain release-gate examples used as routing tests.
