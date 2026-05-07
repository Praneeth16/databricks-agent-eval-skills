# Databricks Agent Eval Skills

A standalone skill repository for evaluating Databricks AI agents and Agent Bricks workflows.

This repo is designed as a **separate overlay** on top of Databricks platform skills, AI Dev Kit skills, and MLflow skills. It does not copy or fork upstream skills. Instead, it adds a Databricks-native evaluation operating system: meta-routing, evaluation planning, trace-to-dataset curation, retrieval diagnostics, tool-calling audits, judge calibration, production monitoring, release gates, and domain-specific evaluation strategies.

## What this repo contains

```text
.assistant/skills/
  databricks-eval-audit/
  curating-traces-into-datasets/
  synthesizing-agent-eval-data/
  evaluating-custom-agents/
  evaluating-knowledge-assistant/
  evaluating-supervisor-agent/
  evaluating-genie-spaces/
  evaluating-document-intelligence/
  evaluating-vector-search-quality/
  debugging-rag-retrieval/
  evaluating-tool-calling/
  auditing-mcp-tooling/
  auditing-uc-function-tools/
  writing-mlflow-judges/
  calibrating-judges-with-human-feedback/
  defining-release-gates/
  setting-up-production-monitoring/
  analyzing-trace-failures/
  analyzing-conversation-failures/
  evaluating-latency-cost/
```

Each skill lives directly under `.assistant/skills/{skill-name}/SKILL.md` for compatibility with Databricks Genie Code style discovery and Claude-style skill systems.

## Design philosophy

- **Separate repo, no duplication:** AI Dev Kit and MLflow skills remain upstream dependencies. This repo composes with them.
- **Meta-skills first:** the top-level skill routes the user to the right evaluation workflow.
- **MLflow as the measurement engine:** use MLflow traces, evaluation datasets, judges, scorers, assessments, and production monitoring as the default evaluation substrate.
- **Databricks-aware but framework-neutral:** support Agent Bricks, custom agents, Knowledge Assistant, Supervisor Agent, Genie, Vector Search, MCP tools, UC functions, and Document Intelligence.
- **Evaluation is continuous:** connect offline evals, SME review, production monitoring, and regression gates.

## How this composes with upstream skills

Use this repo alongside:

- Databricks / AI Dev Kit skills for platform implementation details.
- MLflow skills for tracing, evaluation code, metrics, and debugging.
- This repo for evaluation strategy, routing, domain patterns, and release gates.

The meta-skill `databricks-eval-audit` should be the first skill used when the user asks a broad question like:

- “How should I evaluate this Agent Bricks workflow?”
- “My Knowledge Assistant answers are poor.”
- “The Supervisor Agent is calling the wrong tool.”
- “Can we create release gates for this Databricks agent?”
- “How do I turn production feedback into evals?”

## Install patterns

### Genie Code / Databricks workspace style

Copy the `.assistant/skills/` directory into either a user-level or workspace-level `.assistant/skills/` location supported by your Databricks environment.

```bash
cp -R .assistant/skills /path/to/Workspace/.assistant/
```

### Claude Code style

Copy each folder under `.assistant/skills/` into your Claude skills directory, or point your local agent tooling at this repository.

```bash
mkdir -p ~/.claude/skills
cp -R .assistant/skills/* ~/.claude/skills/
```

## Validation

Run the local validator to catch malformed skill metadata, missing descriptions, and duplicate names.

```bash
python scripts/validate_skill_repo.py
```

## Recommended first test

Ask your agent:

> Evaluate a Databricks Supervisor Agent that calls a Genie space, a Knowledge Assistant, and two MCP tools. We have MLflow traces and SME feedback, but no release gate yet.

Expected behavior:

1. Use `databricks-eval-audit`.
2. Route to `evaluating-supervisor-agent`, `evaluating-tool-calling`, `calibrating-judges-with-human-feedback`, and `defining-release-gates`.
3. Recommend MLflow traces, evaluation datasets, scorer selection, SME review, and production monitoring.

## Non-goals

- This repo does not replace AI Dev Kit.
- This repo does not replace MLflow skills.
- This repo does not hardcode credentials or workspace IDs.
- This repo does not contain customer data, proprietary traces, or regulated examples.
