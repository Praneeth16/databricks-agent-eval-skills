---
name: evaluating-document-intelligence
description: >
  Evaluates Databricks Document Intelligence / IDP pipelines on parse
  fidelity, field extraction, table extraction, classification, and
  downstream agent usefulness of extracted JSON. Use when the surface is
  `parse_document` spans or document-to-JSON workflows. Do NOT use when
  the workflow is plain-text RAG (route to `debugging-rag-retrieval`) or
  when parse is fine and only downstream answer quality is at issue
  (route to `evaluating-knowledge-assistant`).
tier: surface
composes_with:
  - mlflow:tracing
  - mlflow:genai-evaluate
  - mlflow:scorers
  - databricks:agents-deploy
  - databricks:unity-catalog
  - databricks:review-app
next_skills:
  - writing-mlflow-judges
  - curating-traces-into-datasets
  - debugging-rag-retrieval
  - defining-release-gates
databricks_artifacts:
  - mlflow.genai.evaluate
  - mlflow.genai.scorer
  - mlflow.entities.Feedback
  - parse_document
---

# Evaluating Document Intelligence

Produce an evaluation plan and registered scorers for a Databricks Document Intelligence / IDP pipeline. Cover five dimensions: parse fidelity, field extraction, table extraction, classification, and downstream agent usefulness.

## Overview

1. Identify the surface from `parse_document` spans in `mlflow.search_traces` — extracted JSON, page-level layout, OCR confidence.
2. Bootstrap or load the gold corpus UC table `<catalog>.<schema>.idp_gold_v<n>`.
3. For each of five dimensions, register the corresponding scorer and run `mlflow.genai.evaluate`.
4. Slice by `doc-type`, `language`, `layout` from the gold table's `slice_keys` column.
5. Promote production exceptions to eval rows via `curating-traces-into-datasets`.
6. Hand the resulting failure modes off to `writing-mlflow-judges` and the per-slice pass rates to `defining-release-gates`.

## Prerequisites

- Traces from a Document Intelligence endpoint with `parse_document` spans whose output contains `extracted_json`, `pages[].layout`, and `pages[].ocr_confidence`.
- A gold corpus UC Delta table at `<catalog>.<schema>.idp_gold_v<n>` with columns:
  - `doc_id` (string)
  - `expected_fields` (JSON: `{field_name: canonical_value}`)
  - `expected_tables` (array of `{name, schema, rows}`)
  - `expected_class` (string)
  - `slice_keys` (struct: `doc_type`, `language`, `layout`)
- Per-document raw bytes accessible from a UC Volume so reviewers and scorers can re-render pages.
- For regulated documents (PHI, PII, financial PAN, contract counterparties): redaction MUST run before any human labeling. This is a rule, not aspiration. Block the eval pipeline if `redaction_status != 'redacted'` on any row routed to the Review App.

## Sampling the Gold Corpus

Sample ≥1 document per layout class. Layout classes are observed, not assumed; derive them by clustering `pages[].layout` signatures (column count, table count, form-field density, rotation) over a random 200-trace sample.

Required slices (each ≥30 docs before slice metrics are trustworthy):

- per `doc_type` (invoice, claim, EOB, contract, lab report, …)
- per `language`
- per `layout` (single-column, multi-column, scanned-rotated, form-template, mixed-table)
- adversarial: low-OCR-confidence pages (`min(ocr_confidence) < 0.7`), >10-page documents, handwritten annotations, stamped/redacted regions

## Bootstrapping a Gold Corpus from SME Corrections

1. Route a random + uncertainty-sampled stream of production traces to the Review App. Uncertainty = traces with `min(ocr_confidence) < 0.8` or downstream guardrail flags.
2. Reviewers correct extracted JSON in-place — do not ask for free-form notes.
3. On submission, write the corrected JSON to a staging table `<catalog>.<schema>.idp_gold_staging`.
4. A scheduled job promotes staging rows that have ≥2 reviewer agreement to `idp_gold_v<n+1>`.
5. Bump `<n>` only when ≥50 new docs land or a new `doc_type` appears.

## Five Evaluation Dimensions

### 1. Parse fidelity

Per-page character-error-rate (CER) of reconstructed text vs gold. Code-based, not a judge.

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback

@scorer
def page_cer(inputs: dict, outputs: dict, expectations: dict) -> Feedback:
    import Levenshtein
    pages_pred = outputs["pages"]
    pages_gold = expectations["pages_text"]
    cers = [
        Levenshtein.distance(p, g) / max(len(g), 1)
        for p, g in zip(pages_pred, pages_gold)
    ]
    worst = max(cers) if cers else 1.0
    return Feedback(name="page_cer", value=worst <= 0.05, rationale=f"max_cer={worst:.3f}")
```

### 2. Field extraction accuracy

Per-field exact match, with canonicalisation for currency, date, and number fields.

```python
@scorer
def field_exact_match(extracted: dict, gold: dict) -> Feedback:
    misses = [k for k, v in gold.items() if extracted.get(k) != v]
    return Feedback(
        name="field_exact_match",
        value=len(misses) == 0,
        rationale=f"missed={misses}",
    )

@scorer
def field_canonicalised_match(extracted: dict, gold: dict, canonicaliser) -> Feedback:
    """canonicaliser: dict[field_name, callable(str) -> str] for currency/date/number."""
    misses = []
    for k, v in gold.items():
        c = canonicaliser.get(k, lambda x: x)
        if c(extracted.get(k, "")) != c(v):
            misses.append(k)
    return Feedback(
        name="field_canonicalised_match",
        value=len(misses) == 0,
        rationale=f"missed={misses}",
    )
```

Canonicalisers (write once per field type, not per field):

- currency: `"$1,234.50"` and `"USD 1234.5"` → `"USD:1234.50"`
- date: any locale → ISO-8601
- number: strip thousands separators, normalise decimal mark
- enum: lowercase, strip whitespace, map synonyms via UC reference table

### 3. Table extraction

Schema match (column names + order) AND cell-value match rate.

```python
@scorer
def table_cell_match_rate(extracted: list, gold: list) -> Feedback:
    if len(extracted) != len(gold):
        return Feedback(name="table_cell_match_rate", value=False,
                        rationale=f"table_count pred={len(extracted)} gold={len(gold)}")
    matches = total = 0
    for et, gt in zip(extracted, gold):
        if [c["name"] for c in et["schema"]] != [c["name"] for c in gt["schema"]]:
            return Feedback(name="table_cell_match_rate", value=False,
                            rationale=f"schema mismatch on {gt['name']}")
        for er, gr in zip(et["rows"], gt["rows"]):
            for col in gt["schema"]:
                total += 1
                if er.get(col["name"]) == gr.get(col["name"]):
                    matches += 1
    rate = matches / max(total, 1)
    return Feedback(name="table_cell_match_rate", value=rate >= 0.95,
                    rationale=f"rate={rate:.3f} matches={matches}/{total}")
```

### 4. Classification correctness

Multi-class macro-F1 over `expected_class`. Code-based; no judge.

```python
@scorer
def classification_correct(extracted_class: str, gold_class: str) -> Feedback:
    return Feedback(
        name="classification_correct",
        value=extracted_class == gold_class,
        rationale=f"pred={extracted_class!r} gold={gold_class!r}",
    )
```

Aggregate macro-F1 across classes in the post-evaluate notebook step. A single binary scorer is correct here — macro-F1 is computed from the per-row booleans.

### 5. Downstream agent usefulness

Does the extracted JSON support correct downstream answers? LLM judge — route to `writing-mlflow-judges` for the full template; the scorer signature is fixed:

```python
@scorer
def downstream_answer_grounded(
    inputs: dict,
    outputs: dict,
    extracted_json: dict,
    expected_answer: str,
) -> Feedback:
    """PASS iff outputs['answer'] is derivable from extracted_json AND
       matches expected_answer up to canonicalisation. FAIL otherwise."""
    ...
```

The judge reads `extracted_json` plus the agent's `outputs["answer"]` against the gold `expected_answer` for the doc-grounded question. Calibrate against ≥50 Pass and ≥50 Fail SME labels before any release gate uses this verdict.

## Wiring the Scorers

```python
import mlflow

mlflow.genai.evaluate(
    data="<catalog>.<schema>.idp_gold_v3",
    scorers=[
        page_cer,
        field_exact_match,
        field_canonicalised_match,
        table_cell_match_rate,
        classification_correct,
        downstream_answer_grounded,
    ],
    model="endpoints:/idp-extractor-prod",
)
```

Slice metrics: pivot the resulting MLflow run table on `slice_keys.doc_type`, `slice_keys.language`, `slice_keys.layout`. Report per-slice pass rates, not just aggregates.

## Exception → Eval-Row Promotion

Production exceptions (parse failure, schema-validation failure, downstream guardrail flag) are the most informative training data. Route them:

1. Inference Table row with `exception != null` → Review App task.
2. SME redacts (if regulated) → corrects extracted JSON → submits.
3. Promotion job appends to `idp_gold_staging` with `slice_keys` populated from the trace.
4. Bump `idp_gold_v<n>` per the rule above.

Detailed mechanics live in `curating-traces-into-datasets`.

## Use when

- The agent surface contains `parse_document` spans or emits structured JSON from PDFs / images / scans.
- The eval question is "did parsing or extraction work" rather than "did the LLM reason well over text".
- Users report hallucinated field values, missing table rows, wrong document classification, or downstream agents acting on miscoerced extracted data.

## Do not use when

- The workflow is plain-text RAG over already-clean text — route to `debugging-rag-retrieval`.
- Parse output is correct and the question is whether the downstream agent uses it well — route to `evaluating-knowledge-assistant`.
- The user wants OCR engine selection or layout-model architecture advice — that is a platform concern, not an eval skill.
- No gold corpus exists and no production traces exist — bootstrap traces first via `synthesizing-agent-eval-data`.

## Composes with

- mlflow:tracing — `parse_document` span schema
- mlflow:genai-evaluate — scorer execution against `idp_gold_v<n>`
- mlflow:scorers — `@scorer` and `Feedback` entity
- databricks:agents-deploy — endpoint resolution for the IDP model
- databricks:unity-catalog — gold corpus and staging table governance
- databricks:review-app — SME correction surface for bootstrapping gold

## Output

Return:

1. The detected surface (Document Intelligence / IDP) with the trace span evidence.
2. The gold corpus UC table name and per-slice row counts.
3. The five registered scorers (Python source, ready to register).
4. A `mlflow.genai.evaluate` call site wiring all five scorers to the gold table.
5. Per-slice pass-rate targets and which slices currently fall below them.
6. Handoff notes: failure modes for `writing-mlflow-judges`, exception-promotion rules for `curating-traces-into-datasets`, gate thresholds for `defining-release-gates`.

## Anti-Patterns

- Evaluating only document-level success and ignoring per-field accuracy
- Treating presence of a JSON value as correctness without canonicalisation
- ROUGE / BLEU / embedding similarity over reconstructed text instead of CER against gold
- Single holistic "extraction quality" judge instead of one scorer per dimension
- Sampling only clean PDFs; omitting scanned, rotated, low-OCR-confidence, multi-column docs
- Routing PHI / PII / regulated docs to the Review App before redaction
- Reusing dev/test gold rows as judge few-shot (leakage)
- Aggregate metrics with no slice breakdown by doc_type / language / layout
- Letting gold corpus drift: not bumping `idp_gold_v<n>` after a new doc_type appears
- Blaming the LLM for hallucinations when the upstream `parse_document` extraction is wrong

## Example prompts

- "Evaluate our invoice extraction pipeline against the gold corpus in `main.idp.idp_gold_v2`."
- "Our underwriting agent reads scanned claims forms — how do we test parse fidelity per layout?"
- "Build a downstream-usefulness judge for our contracts IDP."
- "Promote yesterday's exception traces into the gold corpus."
- "Define release gates per doc-type for the EOB extraction model."
