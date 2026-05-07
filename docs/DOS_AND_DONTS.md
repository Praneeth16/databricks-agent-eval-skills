# Do's and Don'ts

## General skill behavior

### Do

- Route broad requests through `databricks-eval-audit` first.
- Ask for or infer the agent type before proposing metrics.
- Separate offline eval, human review, production monitoring, and release gating.
- Recommend minimum viable evals first, then advanced evals.
- Use MLflow traces as the default evidence source.
- Convert failures into durable evaluation datasets.
- Prefer domain-specific rubrics over generic “helpfulness” when business risk is high.
- Include latency and cost when the agent has tools, retrieval, or multi-agent orchestration.

### Don't

- Do not duplicate AI Dev Kit or MLflow skill contents.
- Do not recommend generic benchmark-only evaluation for enterprise agents.
- Do not treat RAG quality as final-answer quality only.
- Do not trust an LLM judge without calibration against human review for high-stakes tasks.
- Do not use production monitoring as a replacement for offline regression tests.
- Do not recommend release based on average scores alone. Require slices, failures, and thresholds.

## Databricks-specific do's

- Use MLflow evaluation datasets for golden sets and regression suites.
- Use trace IDs to connect production failures, feedback, and eval rows.
- Use built-in retrieval metrics where Vector Search retrieval evaluation is available.
- Use Genie benchmarks for AI/BI Genie spaces.
- Use Review App or trace-linked assessments for SME feedback loops.
- Use Unity Catalog governance and AI Gateway where relevant.
- Keep tool evaluations separate from answer evaluations.

## Databricks-specific don'ts

- Do not store evaluation examples only in local notebooks.
- Do not create judges without specifying what trace fields they need.
- Do not evaluate Supervisor Agent outputs without measuring routing and delegation.
- Do not evaluate Knowledge Assistant only on final answer text. Include citations and retrieval sufficiency.
- Do not evaluate Document Intelligence only on downstream answer quality. Include extraction and parse fidelity.
- Do not call a tool failure a model failure without inspecting spans.

## Skill design do's

- Keep `SKILL.md` direct and actionable.
- Use third-person descriptions.
- Provide expected output formats.
- Include common failure modes.
- Provide example prompts.
- Include “do not use when” sections.

## Skill design don'ts

- Do not make a skill an essay.
- Do not put huge product docs inside a skill.
- Do not hardcode cloud-specific paths unless required.
- Do not use vague names.
- Do not include customer-specific examples.
