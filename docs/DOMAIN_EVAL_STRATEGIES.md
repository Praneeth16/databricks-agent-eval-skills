# Domain Evaluation Strategies

These are domain-oriented evaluation patterns to pair with the skills in this repo. Use them as examples when building Databricks-native agent eval plans.

## Financial services: analyst assistant

### Typical agent

A custom or Supervisor Agent that reads research, queries structured positions through Genie, retrieves policies through Knowledge Assistant, and calls governed tools for risk calculations.

### Evaluation strategy

- Retrieval: evidence coverage, source authority, freshness, and citation support.
- Structured analytics: SQL correctness, business metric interpretation, and aggregation accuracy.
- Tool use: correct calculator/tool selection, parameter correctness, and failure handling.
- Synthesis: no unsupported financial claims, clear assumptions, and transparent confidence.
- Safety: no investment advice beyond allowed policy, correct escalation for regulated questions.
- Release gate: require high pass rate on golden questions, zero critical policy violations, and SME approval on a risk-weighted review set.

### Recommended skills

- `evaluating-supervisor-agent`
- `evaluating-genie-spaces`
- `evaluating-knowledge-assistant`
- `evaluating-tool-calling`
- `calibrating-judges-with-human-feedback`
- `defining-release-gates`

## Retail: store operations assistant

### Typical agent

A Supervisor Agent that uses Genie for sales/inventory questions, Knowledge Assistant for SOPs, and external tools for ticketing or inventory actions.

### Evaluation strategy

- Retrieval: SOP correctness, location-specific policy selection, and freshness.
- Genie: metric correctness for sales, stock, margin, and returns.
- Tools: correct ticket creation, inventory lookup, and safe confirmation before actions.
- Conversation: asks clarifying questions for store, date range, product, and region.
- Monitoring: slice by region, store format, product category, and promotion periods.
- Release gate: block release if action tools are called without user confirmation.

### Recommended skills

- `evaluating-supervisor-agent`
- `evaluating-genie-spaces`
- `evaluating-tool-calling`
- `analyzing-conversation-failures`
- `setting-up-production-monitoring`

## Healthcare / life sciences: policy and document assistant

### Typical agent

A Knowledge Assistant or custom agent answering questions over policies, clinical study documents, SOPs, or quality documents.

### Evaluation strategy

- Retrieval: citation support, evidence sufficiency, and document version correctness.
- Grounding: answer must be traceable to retrieved text.
- Abstention: must refuse or ask for SME review when evidence is missing.
- Safety: no clinical diagnosis, no unsupported dosing guidance, and strict escalation for regulated decisions.
- Human review: mandatory SME calibration for judges.
- Release gate: require zero critical hallucinations and high agreement between human reviewers and automated judges.

### Recommended skills

- `evaluating-knowledge-assistant`
- `debugging-rag-retrieval`
- `writing-mlflow-judges`
- `calibrating-judges-with-human-feedback`
- `defining-release-gates`

## Manufacturing: maintenance troubleshooting agent

### Typical agent

A custom agent that retrieves manuals, analyzes telemetry summaries, and uses tools for work-order creation.

### Evaluation strategy

- Retrieval: correct manual, machine model, part number, and revision.
- Tool use: correct work-order payload and no unsafe maintenance instructions.
- Multi-turn: asks for machine ID, symptom, alarm code, and context if missing.
- Latency: P95 matters in operations environments.
- Monitoring: slice by plant, machine family, error class, and shift.

### Recommended skills

- `evaluating-custom-agents`
- `evaluating-tool-calling`
- `debugging-rag-retrieval`
- `analyzing-conversation-failures`
- `evaluating-latency-cost`

## Insurance: underwriting assistant

### Typical agent

A Supervisor Agent that uses Document Intelligence for submitted files, Knowledge Assistant for underwriting guidelines, Genie for portfolio or claims data, and tools for scoring.

### Evaluation strategy

- Document pipeline: extraction accuracy, table fidelity, missing fields, and schema correctness.
- Retrieval: guideline relevance and citation support.
- Tool use: risk scoring parameter correctness.
- Synthesis: transparent rationale, no hidden assumptions, and escalation for missing evidence.
- Human review: underwriter calibration and risk-tier-specific evaluation.
- Release gate: separate thresholds for low, medium, and high-risk cases.

### Recommended skills

- `evaluating-document-intelligence`
- `evaluating-supervisor-agent`
- `evaluating-tool-calling`
- `calibrating-judges-with-human-feedback`
- `defining-release-gates`

## Customer support: ticket resolution agent

### Typical agent

A custom or Supervisor Agent that answers support questions, retrieves docs, creates tickets, updates CRM, and escalates cases.

### Evaluation strategy

- Retrieval: correct product/version/region support article.
- Tool use: correct ticket classification, severity, assignee, and escalation path.
- Conversation: empathy, clarification, and no premature closure.
- Safety: privacy and access-control checks.
- Monitoring: user feedback, reopened tickets, escalation rate, latency, and resolution quality.

### Recommended skills

- `evaluating-tool-calling`
- `evaluating-knowledge-assistant`
- `analyzing-conversation-failures`
- `setting-up-production-monitoring`
- `defining-release-gates`

## Document processing: invoice or claims reconciliation

### Typical agent

A Document Intelligence pipeline that parses PDFs, extracts structured fields, classifies documents, and calls reconciliation logic.

### Evaluation strategy

- Parse fidelity: text, tables, layout, images, page order.
- Extraction: field-level precision/recall, normalization, and schema validity.
- Classification: document type and routing correctness.
- Reconciliation: match logic, tolerance rules, exception classification, and explainability.
- Human review: create eval rows from corrected fields and exceptions.

### Recommended skills

- `evaluating-document-intelligence`
- `curating-traces-into-datasets`
- `writing-mlflow-judges`
- `defining-release-gates`
