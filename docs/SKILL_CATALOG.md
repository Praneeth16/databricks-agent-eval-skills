# Skill Catalog

## Meta

- `databricks-eval-audit`: audits an existing Databricks agent eval pipeline across MLflow tracing, scorers, judge calibration, Review App, eval datasets, monitoring, and release gates; detects the agent surface; routes to ≤4 specialist skills.

## Dataset creation

- `curating-traces-into-datasets`: converts traces and feedback into durable eval datasets.
- `synthesizing-agent-eval-data`: creates synthetic and adversarial eval examples.

## Agent-type evaluation

- `evaluating-custom-agents`: evaluates custom ResponsesAgent-style applications.
- `evaluating-knowledge-assistant`: evaluates grounded document QA agents.
- `evaluating-supervisor-agent`: evaluates multi-agent orchestration systems.
- `evaluating-genie-spaces`: evaluates Genie spaces and natural-language analytics.
- `evaluating-document-intelligence`: evaluates document parsing, extraction, classification, and downstream agent use.

## Retrieval

- `evaluating-vector-search-quality`: evaluates retrieval quality, metrics, search strategies, and reranking.
- `debugging-rag-retrieval`: diagnoses retrieval and grounding failures.

## Tools

- `evaluating-tool-calling`: evaluates tool choice, parameters, retries, and output use.
- `auditing-mcp-tooling`: audits MCP server/tool integration quality and governance.
- `auditing-uc-function-tools`: checks whether Unity Catalog function tools are appropriate and safe.

## Judges and feedback

- `writing-mlflow-judges`: creates judges, scorers, and rubrics for Databricks/MLflow evals.
- `calibrating-judges-with-human-feedback`: compares judges against SME feedback and improves rubrics.

## Monitoring and release

- `defining-release-gates`: creates go/no-go criteria for agent releases.
- `setting-up-production-monitoring`: designs live monitoring based on traces, judges, and feedback.

## Debugging

- `analyzing-trace-failures`: analyzes span-level root causes.
- `analyzing-conversation-failures`: evaluates multi-turn failures.
- `evaluating-latency-cost`: analyzes latency, token, and cost bottlenecks.
