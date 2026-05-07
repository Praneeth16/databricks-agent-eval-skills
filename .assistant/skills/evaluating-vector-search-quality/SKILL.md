---
name: evaluating-vector-search-quality
description: >
  Scores a Databricks Vector Search index against a UC gold-chunk table
  with `mlflow.genai.scorer`s (recall@k, precision@k, MRR, nDCG@k,
  gold_in_top_k) via `mlflow.genai.evaluate`, sweeping query_type,
  score_threshold, filters, and embedding swaps. Use when the agent
  calls `index.similarity_search`, retrieval is the bottleneck, and gold
  exists or can be built. Do NOT use when no index is queried, failure
  is answer synthesis, or no gold labels can be sourced.
tier: subsystem
composes_with:
  - mlflow:genai-evaluate
  - mlflow:scorers
  - mlflow:tracing
  - databricks:vector-search
  - databricks:unity-catalog
databricks_artifacts:
  - databricks.vector_search.client.VectorSearchClient
  - mlflow.genai.scorer
  - mlflow.genai.evaluate
  - mlflow.entities.Feedback
  - <catalog>.<schema>.retrieval_gold_v<n>
next_skills:
  - debugging-rag-retrieval
  - synthesizing-agent-eval-data
  - analyzing-trace-failures
---

# Evaluating Vector Search Quality

Produce a retrieval evaluation run that scores a Databricks Vector Search index against a governed UC gold-chunk table on recall@k, precision@k, MRR, nDCG@k, and `gold_in_top_k`, then sweeps `query_type`, `score_threshold`, filters, and embedding model variants.

## Overview

1. Confirm the agent calls `VectorSearchClient.get_index(...).similarity_search(...)` and identify the index name, embedding model, and current `query_type`.
2. Locate or build the gold UC table `<catalog>.<schema>.retrieval_gold_v<n>` with columns `query_id`, `query`, `gold_chunk_ids` (array<string>), `slice_keys` (struct or map).
3. Register the five retrieval scorers below as `mlflow.genai.scorer` returning `Feedback`.
4. Run `mlflow.genai.evaluate` with the gold table as `data` and a retrieval predict_fn that calls `index.similarity_search`.
5. Sweep configurations: `query_type` (`HYBRID` vs `ANN`), `score_threshold`, metadata filters, and embedding model swap. One MLflow run per config.
6. Diagnose low recall@k by routing to corpus, embedding, or query causes (decision tree below). Hand off to next skills.

## Prerequisites

- Index reachable via `VectorSearchClient().get_index(endpoint_name=..., index_name=...)`.
- A retrieval gold UC table at `<catalog>.<schema>.retrieval_gold_v<n>`. If absent, route to `synthesizing-agent-eval-data` to generate query→gold-chunk pairs from the source corpus, or to `analyzing-trace-failures` if production traces with thumbs-down feedback exist (label discovery).
- MLflow experiment connected; `mlflow.genai.evaluate` available.
- The chunk IDs in `gold_chunk_ids` exactly match the `id` column returned by the index.

## Gold Table Schema

```
<catalog>.<schema>.retrieval_gold_v<n>
  query_id        STRING  NOT NULL
  query           STRING  NOT NULL
  gold_chunk_ids  ARRAY<STRING> NOT NULL  -- ordered if relevance-graded
  slice_keys      MAP<STRING, STRING>     -- e.g. {"tenant":"acme","doc_type":"policy"}
```

Target ≥100 queries, ≥30 per slice. Each query needs ≥1 gold chunk; ≥3 is typical for recall@k.

## Choosing k

- Default sweep: k ∈ {5, 10, 20}. Report all three.
- k = 5: tight reranker / final answer context window.
- k = 10: typical RAG default.
- k = 20: upper bound when a downstream reranker exists.
- Do not sweep k > 50 unless the agent itself retrieves at that depth.

## Hybrid vs ANN Decision Tree

```
Is the corpus dominated by exact tokens, codes, IDs, SKUs, statute numbers?
├── Yes → query_type = "HYBRID"
└── No  → Are queries mostly natural-language paraphrases of dense content?
         ├── Yes → query_type = "ANN"
         └── Mixed → run both, pick the one with higher recall@k on the
                     gold set; if within 2 points, pick HYBRID for
                     robustness on rare-token queries.
```

Always evaluate both on the same gold set before committing.

## Retrieval Scorers

Each scorer reads `outputs["retrieved_ids"]` (list[str], rank-ordered) and `inputs["gold_chunk_ids"]` from the gold row and returns a `Feedback`.

```python
from mlflow.genai.scorers import scorer
from mlflow.entities import Feedback
import math

def _hits(retrieved: list[str], gold: list[str], k: int) -> list[bool]:
    g = set(gold)
    return [r in g for r in retrieved[:k]]

@scorer
def recall_at_k(inputs, outputs, k: int = 10) -> Feedback:
    gold = inputs["gold_chunk_ids"]
    hit = sum(_hits(outputs["retrieved_ids"], gold, k))
    val = hit / len(gold) if gold else 0.0
    return Feedback(name=f"recall_at_{k}", value=val,
                    rationale=f"hit={hit}/{len(gold)} in top-{k}")

@scorer
def precision_at_k(inputs, outputs, k: int = 10) -> Feedback:
    hits = _hits(outputs["retrieved_ids"], inputs["gold_chunk_ids"], k)
    val = sum(hits) / k
    return Feedback(name=f"precision_at_{k}", value=val,
                    rationale=f"{sum(hits)}/{k} retrieved are gold")

@scorer
def mrr(inputs, outputs) -> Feedback:
    gold = set(inputs["gold_chunk_ids"])
    for i, rid in enumerate(outputs["retrieved_ids"], start=1):
        if rid in gold:
            return Feedback(name="mrr", value=1.0 / i,
                            rationale=f"first gold at rank {i}")
    return Feedback(name="mrr", value=0.0, rationale="no gold retrieved")

@scorer
def ndcg_at_k(inputs, outputs, k: int = 10) -> Feedback:
    gold = inputs["gold_chunk_ids"]
    rel = {gid: (len(gold) - i) for i, gid in enumerate(gold)}  # graded by gold order
    dcg = sum(rel.get(r, 0) / math.log2(i + 2)
              for i, r in enumerate(outputs["retrieved_ids"][:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    val = dcg / idcg if idcg else 0.0
    return Feedback(name=f"ndcg_at_{k}", value=val,
                    rationale=f"dcg={dcg:.3f} idcg={idcg:.3f}")

@scorer
def gold_in_top_k(inputs, outputs, k: int = 10) -> Feedback:
    val = any(_hits(outputs["retrieved_ids"], inputs["gold_chunk_ids"], k))
    return Feedback(name=f"gold_in_top_{k}", value=bool(val),
                    rationale=f"top-{k} contains gold: {val}")
```

`gold_in_top_k` is the binary sanity scorer. Use it as the release-gate signal; use the others for diagnosis.

## Evaluate Call Site

```python
import mlflow
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient()
index = vsc.get_index(endpoint_name=ENDPOINT, index_name=INDEX)

def retrieve(row):
    res = index.similarity_search(
        query_text=row["query"],
        columns=["id", "content"],
        num_results=K,
        query_type=QUERY_TYPE,            # "HYBRID" or "ANN"
        score_threshold=SCORE_THRESHOLD,  # None or float
        filters=row.get("filters"),       # dict or None
    )
    rows = res["result"]["data_array"]
    return {"retrieved_ids": [r[0] for r in rows]}

with mlflow.start_run(run_name=f"vs_{QUERY_TYPE}_k{K}"):
    mlflow.log_params({"index": INDEX, "query_type": QUERY_TYPE,
                       "k": K, "score_threshold": SCORE_THRESHOLD})
    mlflow.genai.evaluate(
        data=f"{CAT}.{SCH}.retrieval_gold_v{N}",
        predict_fn=retrieve,
        scorers=[recall_at_k, precision_at_k, mrr, ndcg_at_k, gold_in_top_k],
    )
```

One MLflow run per (query_type, k, score_threshold, filter, embedding_model) tuple. Compare runs in `mlflow.search_runs`.

## Experiment Sweeps

Run each as a separate MLflow run with the same `predict_fn` shape:

- `query_type`: `"HYBRID"` vs `"ANN"`. Compare per slice; HYBRID typically wins on rare-token queries.
- `score_threshold`: sweep `None`, `0.5`, `0.6`, `0.7`. Higher thresholds trade recall for precision.
- Filters: `filters={"doc_type": "policy"}` etc. Gold queries must carry the matching `slice_keys`.
- Embedding model swap: rebuild the index against an alternate Foundation Model embedding endpoint; compare same gold set.
- Reranking: when a reranker is in the pipeline, evaluate retrieval pre- and post-rerank with the same scorers.

## Low Recall@k Triage

When `recall@10 < 0.7`, partition by cause:

```
Inspect failing queries (gold_in_top_10 = False):

1. Is gold absent from the index? Check `index.scan(...)` or count rows.
   ├── Yes → corpus issue → fix ingestion / chunking / coverage.
   └── No  → continue.

2. Re-embed the gold chunk text with the index's embedding model.
   Cosine-rank against the query embedding offline. Is gold in the top 100?
   ├── No  → embedding issue → swap embedding model or fine-tune;
   │         re-run with a stronger Foundation Model embedding endpoint.
   └── Yes → continue.

3. Inspect the query string. Is it under-specified, multi-intent,
   or full of pronouns?
   ├── Yes → query issue → add query rewriting / decomposition upstream.
   └── No  → ranking issue → flip query_type or lower score_threshold.
```

## Use when

- The agent's trace shows a `vector_search` span calling `index.similarity_search(...)`.
- A retrieval gold table exists at `<catalog>.<schema>.retrieval_gold_v<n>` or can be built.
- Final-answer quality is suspect and retrieval has not been measured in isolation.
- Comparing index variants: HYBRID vs ANN, threshold sweeps, embedding swaps, reranker on/off.

## Do not use when

- No `vector_search` span in traces — diagnose with `debugging-rag-retrieval` first.
- The failure is citation faithfulness or answer synthesis — use `evaluating-knowledge-assistant`.
- No gold chunks and no path to label them — route to `synthesizing-agent-eval-data` (synthesize from corpus) or `analyzing-trace-failures` (mine thumbs-down for label discovery).
- The user wants only the final-answer pass rate — retrieval-only metrics will mislead.

## Composes with

- mlflow:genai-evaluate — `mlflow.genai.evaluate(data=..., predict_fn=..., scorers=...)`
- mlflow:scorers — `@scorer` decorator and `Feedback` entity
- mlflow:tracing — `vector_search` span inspection on real traces
- databricks:vector-search — `VectorSearchClient`, `index.similarity_search`, index management
- databricks:unity-catalog — governed gold table at `<catalog>.<schema>.retrieval_gold_v<n>`

## Output

Return:

1. The five registered scorers, ready to import.
2. A `mlflow.genai.evaluate` call site parameterized by `(query_type, k, score_threshold, filters, embedding_model)`.
3. A sweep matrix: at minimum `{HYBRID, ANN} × {5, 10, 20}` plus one threshold sweep.
4. Per-slice recall@k, precision@k, MRR, nDCG@k, `gold_in_top_k` from the resulting MLflow runs.
5. A diagnosis: corpus vs embedding vs query vs ranking, with the failing `query_id`s as evidence.
6. Handoff: `debugging-rag-retrieval` for end-to-end RAG triage, `synthesizing-agent-eval-data` if the gold set was undersized, `analyzing-trace-failures` if production label discovery is needed.

## Anti-Patterns

- Reporting only average cosine similarity instead of recall@k / nDCG@k against gold.
- Assuming HYBRID always wins; never measuring ANN on the same gold set.
- Evaluating retrieval with the final-answer judge as the only signal.
- Gold table without `slice_keys`, hiding per-tenant or per-doc-type regressions.
- `gold_chunk_ids` IDs that do not match the index's returned `id` column.
- Sweeping k > 50 when the agent only consumes top-10.
- Reusing a single random query set across embedding swaps without re-checking gold coverage in the new index.
- CSV gold sets in DBFS instead of governed UC Delta `<catalog>.<schema>.retrieval_gold_v<n>`.
- Score-threshold tuning before fixing a corpus-coverage gap.
- Mocking `index.similarity_search` in eval; must hit the real index.

## Example prompts

- "Compare HYBRID vs ANN on our policy-doc Vector Search index against the gold set."
- "Recall@10 dropped after we swapped embedding models — diagnose and route."
- "Wire retrieval scorers into mlflow.genai.evaluate for our knowledge-assistant index."
- "We have no retrieval gold table yet — what do we do before evaluating Vector Search?"
