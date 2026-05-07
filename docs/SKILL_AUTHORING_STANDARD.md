# Skill Authoring Standard

Repository policy for skills. Authoring style and structure live in [`/meta-skill.md`](../meta-skill.md). Read that first. This file adds only repo-specific policy.

## Skill location

Every skill lives at:

```text
.assistant/skills/{skill-name}/SKILL.md
```

If a skill needs supplementary reference material, add a sibling file:

```text
.assistant/skills/{skill-name}/REFERENCE.md
```

Do not nest references deeper than one level.

## Manifest

Every skill must have a matching entry in `skills_manifest.json`. Required fields:

- `name` — matches folder and frontmatter
- `path` — `.assistant/skills/{name}`
- `description` — exact copy of frontmatter `description`
- `tier` — one of `meta`, `surface`, `subsystem`, `lifecycle`
- `composes_with` — upstream skill IDs
- `databricks_artifacts` — concrete primitives the skill emits or reads
- `next_skills` — canonical follow-on skills

The validator enforces equality between manifest and frontmatter. Drift fails the build.

## Databricks alignment rules

A skill's directives must prefer Databricks-native primitives over ad-hoc alternatives:

- MLflow traces and `mlflow.genai.evaluate` over ad-hoc CSV scoring scripts
- `mlflow.genai.scorer` over inline judge functions
- Trace-linked human feedback (Review App, MLflow assessments) over disconnected surveys
- Vector Search retrieval evaluation primitives over generic similarity metrics
- Genie benchmarks for Genie spaces
- Supervisor Agent routing and delegation scorers for multi-agent systems
- MCP or governed tool patterns for dynamic external integrations
- Unity Catalog functions only when the structured query surface is known and stable
- Inference Tables + Lakehouse Monitoring for production monitoring
- Databricks Asset Bundles for any deployable artifact (jobs, monitors, endpoints)

A skill that recommends an ad-hoc workflow when a Databricks-native primitive exists fails review.

## Security and governance rules

- No secrets in skills, examples, or fixtures
- No customer data, regulated examples, or proprietary traces
- No instructions that bypass Unity Catalog, AI Gateway, or workspace permissioning
- No destructive operations without explicit user confirmation
- Evaluation artifacts (datasets, scorers, judges, monitors) are governed assets — name the catalog and schema

## Composition with upstream skills

Defer platform mechanics to upstream skills. Reference by stable ID in frontmatter `composes_with` and in a `## Composes with` section. If the upstream skill is missing in the user's environment, the agent must fail loudly, not invent procedures.

Stable upstream IDs used in this repo:

- `mlflow:tracing`, `mlflow:genai-evaluate`, `mlflow:scorers`, `mlflow:registry`
- `databricks:agents-deploy`, `databricks:vector-search`, `databricks:genie`, `databricks:asset-bundles`, `databricks:lakehouse-monitoring`, `databricks:inference-tables`, `databricks:review-app`, `databricks:unity-catalog`, `databricks:model-serving`

Add new IDs to `skills_manifest.json` `composes_with_registry` (top-level array) before referencing.

## Review checklist

Before merging a skill, confirm:

1. `python scripts/validate_skill_repo.py` passes
2. Skill names exactly one task (build artifact OR run process)
3. Skill names ≥1 concrete Databricks primitive
4. Anti-patterns are one-liners
5. No wisdom prose, no citations, no instructor framing
6. `composes_with`, `databricks_artifacts`, `next_skills` present in frontmatter and manifest
7. Tested against a fresh agent on a fixture in `tests/fixtures/`
