# How to Write Good Skills

Authoring guide for skills in this repository. Apply when writing or revising a `SKILL.md`.

## Who Reads Skills

Skills are instructions for a coding agent helping a user evaluate a Databricks AI agent. The agent is smart, knows MLflow, Python, and SQL, and does not need motivation. It needs domain-specific directives it would not otherwise have: which judge to write, which scorer to register, which Unity Catalog table to read, which DAB resource to emit, which Review App workflow to start.

Some skills guide the agent to **build an artifact** (judge prompt, scorer, eval dataset, monitoring job). Others guide the agent to **run a process** (error analysis on traces, judge calibration with SMEs, release-gate evaluation). Every skill must do one of these clearly.

## Writing Principles

### Write directives, not wisdom

Tell the agent what to do. Do not explain why at length.

Bad: "It is important to note that LLM judges produce noisy verdicts when given vague rubrics, so you should be careful about how you specify them."

Good: "Each judge checks exactly one failure mode. Output is binary pass/fail. Provide ≥3 few-shot examples per class."

### Cut general knowledge

Only keep information the agent would not already know. The agent knows what MLflow is, how `pip install` works, what JSON looks like, what a Databricks notebook is. The agent does not know your failure taxonomy, your Unity Catalog schema layout, or which `mlflow.genai.scorer` to register for a Supervisor Agent.

Cut:
- What things are (`A trace is the record of an agent's...`)
- Why things matter (`Evaluation is critical because...`)
- Tool inventories (`Databricks supports MLflow, Inference Tables, Lakehouse Monitoring, Genie...`)
- Academic citations and instructor quotes
- Generic project-management advice

Keep:
- Concrete decision rules with thresholds
- Templates with filled-in examples
- Anti-patterns observed in real Databricks agent traces
- Required artifacts and their schemas

### Scope to one task

Every sentence should help the agent build the artifact or run the process the skill names. If a sentence does not, cut it. If a skill spans two tasks, split the skill.

### Start with the simplest correct path

Present the default approach first. Add advanced variants only when prerequisites are met.

Bad: listing random sampling, uncertainty sampling, and failure-driven sampling as equivalent.

Good: "Start with random sampling from the inference table. If automated scorers exist, add uncertainty sampling on traces where scorers disagree. If production monitoring is live, add failure-driven sampling on traces flagged by guardrails."

### Be concrete

Vague directives are useless. Show what good looks like with a worked Databricks example.

Bad: "Write clear pass/fail criteria for the judge."

Good:
```
Pass: Response cites at least one document from the retrieved
context and every numeric claim appears verbatim in a cited chunk.
Fail: Response cites no document, or contains a numeric claim
not present in any retrieved chunk.
```

### Name concrete Databricks primitives

A directive that names no primitive is wisdom. Name the artifact.

Bad: "Use Databricks evaluation tooling to score the agent."

Good: "Register a `mlflow.genai.scorer` for each failure mode, run `mlflow.genai.evaluate(data=eval_dataset_uc_table, scorers=[...], model=agent)`, and read the judge verdicts from `runs:/<run_id>/eval/results`."

Every skill must name at least one of:
- A specific MLflow API call (`mlflow.genai.evaluate`, `mlflow.genai.scorer`, `mlflow.update_run`, etc.)
- A Unity Catalog table or schema convention (`<catalog>.<schema>.eval_dataset_v1`)
- A Databricks Asset Bundle resource (job, model serving endpoint, monitoring config)
- A Review App / Inference Table / Lakehouse Monitoring artifact
- A model-serving endpoint or registered model alias

### Anti-patterns are one-liners

Do not write paragraph-length warnings. List domain-specific mistakes one per line.

Bad:
> "It is generally considered problematic to use ROUGE or BERTScore as a primary evaluation signal for generative output, because these metrics measure only surface-level lexical or embedding overlap and do not align with..."

Good:
- ROUGE, BERTScore, or embedding similarity as primary scorer for generated answers
- Single holistic "helpfulness" judge instead of per-failure-mode judges
- Likert 1-5 scale instead of binary pass/fail
- Mocked traces in eval; agent must run with `mlflow.start_span` enabled
- `mlflow.genai.evaluate` without specifying a labeled dataset
- Scoring Knowledge Assistant on retrieval recall alone, ignoring citation correctness

If a warning needs a paragraph, it is wisdom. Convert to a directive in the main body.

### No citations, no quotes

Do not cite papers, instructors, or blog posts. State the rule directly. If the rule is correct, the citation adds nothing for the agent.

### Compose with upstream skills explicitly

This repo is an overlay. When upstream Databricks / AI Dev Kit / MLflow skills cover platform mechanics, defer by name in a `## Composes with` section. Use stable identifiers, not prose.

```
## Composes with
- mlflow:tracing — for `mlflow.start_span` setup
- databricks:agents-deploy — for endpoint registration
- databricks:vector-search — for index creation and querying
```

If the upstream skill is missing, the user's agent should fail loudly, not silently fall back to invented procedures.

## Skill Structure

```yaml
---
name: skill-name
description: >
  What this skill does. Use when [triggers]. Do NOT use when [exclusions].
composes_with:
  - mlflow:<skill>
  - databricks:<skill>
databricks_artifacts:
  - <primitive>
next_skills:
  - <skill-name>
---
```

```markdown
# Skill Title

One line stating what the agent will produce or do.

## Overview
Numbered procedure, 3-7 steps.

## Prerequisites
Only if applicable. Name MLflow tracing, Inference Table, Vector Search index, etc.

## Core Instructions
Directives organized by topic. Concrete examples inline.

## Composes with
Upstream skill IDs. One per line.

## Anti-Patterns
One line each. Domain-specific.
```

Sections beyond `Overview` and `Core Instructions` are flexible. Use what the skill needs.

## File Size

Keep `SKILL.md` under 500 lines. If the skill exceeds this, split reference material into a sibling file one level deep (`skill-name/REFERENCE.md`). Do not nest references.

## Naming

- Lowercase, hyphenated: `write-mlflow-judge`, `error-analysis-traces`.
- Action-oriented. The name is what the agent will do.
- Specific. `validate-judge` not `judge-helpers`. `evaluate-supervisor-agent` not `supervisor-stuff`.

## Authoring Anti-Patterns

- Wisdom prose ("it is critical to..."), framing, motivation
- Redefining MLflow / Databricks concepts the agent already knows
- Boilerplate "Recommended Databricks primitives" lists that name everything and commit to nothing
- Don'ts as multi-paragraph cautionary tales instead of one-line anti-patterns
- Skills that span multiple tasks (split them)
- Skills that produce no concrete artifact and run no concrete process
- Frontmatter `description` that says *what* but not *when to use* and *when not to*
- Cross-skill content duplication; if 3+ skills repeat the same block, extract to a shared file

## Testing a Skill

After writing or revising, exercise the skill against a fresh agent on a realistic Databricks scenario. The author always knows too much.

For skills that emit code or DAB resources, the test must execute the artifact end-to-end (run the `mlflow.genai.evaluate`, deploy the bundle to a dev workspace, hit the endpoint). For skills that guide a process, the test is whether the agent reaches a correct go/no-go conclusion on a labeled fixture in `tests/fixtures/`.

A skill that has not been tested against a fresh agent is not done.
