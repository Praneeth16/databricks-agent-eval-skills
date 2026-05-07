# Testing Playbook

This playbook explains how to test both the skills themselves and the Databricks agents the skills evaluate.

## 1. Test the skill router

Use broad user prompts and assert the selected skills.

Example:

```yaml
prompt: "My Supervisor Agent is expensive and keeps calling the wrong tools."
expected_skills:
  - databricks-eval-audit
  - evaluating-supervisor-agent
  - evaluating-tool-calling
  - evaluating-latency-cost
```

## 2. Test each skill with canonical fixtures

Each fixture should contain:

- agent type
- data sources
- tool types
- available traces
- human feedback availability
- known failure modes
- expected evaluation plan

## 3. Test output quality

Score outputs on:

- routing accuracy
- Databricks alignment
- metric coverage
- actionability
- risk awareness
- absence of outdated or unsafe guidance

## 4. Test product-boundary awareness

The agent should:

- recommend Genie benchmarks for Genie spaces
- recommend Vector Search retrieval evaluation for retrieval quality
- recommend MLflow traces and datasets for offline evals
- recommend SME feedback / Review App for judge calibration
- recommend MCP or governed tool patterns where dynamic external tool use is required

The agent should not:

- treat a notebook-only CSV as the durable eval store
- evaluate Supervisor Agent only on final output
- evaluate Knowledge Assistant without citation support
- recommend Unity Catalog functions for every tool integration
- release based only on aggregate averages

## 5. Test regression gates

A release gate should include:

- minimum sample size
- critical failure blockers
- slice-level thresholds
- latency / cost thresholds
- human-review criteria
- monitoring plan
- rollback or remediation plan

## 6. Local validator

Run:

```bash
python scripts/validate_skill_repo.py
```

## 7. Suggested acceptance thresholds for the skill library

- 100% of skills have valid frontmatter.
- 100% of descriptions are third-person and explain when to use the skill.
- 100% of broad prompts route to at least one correct specialized skill.
- 90%+ of generated eval plans include MLflow traces or evaluation datasets when relevant.
- 90%+ of high-risk domain plans include human review or judge calibration.
- 0 critical product-boundary errors.
