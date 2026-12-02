"""Step 3 -- the three retrievers, and a comparison across all queries.

Every retriever has the same signature:

    search_vX(query: str, top_k: int = 5) -> list[str]

A query string goes in, a ranked list of doc_ids comes out. Nothing from
questions.json reaches them, so a retriever cannot see the answer key even by
accident.

  v1  dense       cosine nearest neighbours from the Chroma collection
  v2  hybrid      dense and BM25 lists fused with reciprocal rank fusion
  v3  rerank      v2's top candidates re-scored by a cross-encoder

Running this file scores all three over data/questions.json and prints the
comparison. Redirect it to keep the result:

    python 3_retrievers.py > step3_results.txt
"""

import importlib.util
import json
import os
import time
from types import SimpleNamespace

import numpy as np
from sentence_transformers import CrossEncoder

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_DEPTH = 15  # how many each arm contributes before fusion / reranking
RRF_K = 60            # standard reciprocal rank fusion constant
TOP_K = 5
WARMUP = 3            # untimed calls, so lazy loading is not billed to query 1

HERE = os.path.dirname(os.path.abspath(__file__))
_state = None
_cross_encoder = None


def _index_module():
    """Import 2_index.py, whose name cannot be used in an import statement."""
    spec = importlib.util.spec_from_file_location(
        "index_module", os.path.join(HERE, "2_index.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def state():
    """Load the model, the indexes and the corpus once; later calls reuse them."""
    global _state
    if _state is None:
        idx = _index_module()
        docs = idx.load_docs()
        bm25, doc_ids = idx.build_bm25(docs)
        _state = SimpleNamespace(
            device=idx.DEVICE,
            model=idx.load_model(),
            collection=idx.load_vector_index(),
            bm25=bm25,
            doc_ids=doc_ids,
            text_by_id={d["doc_id"]: d["text"] for d in docs},
            tokenize=idx.tokenize,
        )
    return _state


def get_cross_encoder():
    """Loaded separately: only v3 needs it, and it is another model download."""
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(CROSS_ENCODER_NAME, device=state().device)
    return _cross_encoder


def dense_search(query, n):
    """Cosine nearest neighbours. The query is embedded at call time."""
    s = state()
    vec = s.model.encode([query], normalize_embeddings=True)
    return s.collection.query(query_embeddings=vec.tolist(), n_results=n)["ids"][0]


def bm25_search(query, n):
    """Keyword scoring over the corpus, tokenized the same way as the index."""
    s = state()
    scores = s.bm25.get_scores(s.tokenize(query))
    return [s.doc_ids[i] for i in np.argsort(scores)[::-1][:n]]


def rrf_fuse(rankings, k=RRF_K):
    """Reciprocal rank fusion: combine lists by rank, never by raw score.

    Cosine similarity and BM25 scores live on incompatible scales, so adding
    them needs an arbitrary normalisation. RRF reads only positions, which
    removes that choice: a document high in either list scores well, one high
    in both scores best.
    """
    fused = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)


def hybrid_candidates(query, depth=CANDIDATE_DEPTH):
    return rrf_fuse([dense_search(query, depth), bm25_search(query, depth)])


def search_v1_dense(query, top_k=TOP_K):
    return dense_search(query, top_k)


def search_v2_hybrid(query, top_k=TOP_K):
    return hybrid_candidates(query)[:top_k]


def search_v3_rerank(query, top_k=TOP_K):
    """Cheap recall, expensive precision.

    The cross-encoder reads query and document together instead of comparing
    two independently built vectors, which is why it can rank better and why it
    costs one model pass per candidate rather than one per query.
    """
    candidates = hybrid_candidates(query)[:CANDIDATE_DEPTH]
    s = state()
    scores = get_cross_encoder().predict(
        [(query, s.text_by_id[doc_id]) for doc_id in candidates]
    )
    return [candidates[i] for i in np.argsort(scores)[::-1][:top_k]]


RETRIEVERS = {
    "v1 dense": search_v1_dense,
    "v2 hybrid": search_v2_hybrid,
    "v3 rerank": search_v3_rerank,
}


def rank_of(target_doc_id, retrieved):
    """1-based position of the answer key, or 0 when it was not retrieved."""
    return retrieved.index(target_doc_id) + 1 if target_doc_id in retrieved else 0


def run(fn, questions):
    """Rank and wall time for every query, after an untimed warm-up."""
    for q in questions[:WARMUP]:
        fn(q["question"])

    ranks, timings = [], []
    for q in questions:
        t0 = time.perf_counter()
        retrieved = fn(q["question"])
        timings.append((time.perf_counter() - t0) * 1000)
        ranks.append(rank_of(q["target_doc_id"], retrieved))
    return ranks, timings


def markdown_table(header, rows):
    """Pad every column to its widest cell, so the table lines up as plain text."""
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    line = lambda cells: "| " + " | ".join(
        str(c).ljust(w) for c, w in zip(cells, widths)
    ) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), rule] + [line(r) for r in rows])


def main():
    with open(os.path.join(HERE, "data", "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)
    n_docs = len(state().text_by_id)
    print(f"corpus {n_docs} docs | {len(questions)} queries | top_k {TOP_K} | "
          f"device {state().device}\n")

    all_ranks, rows = {}, []
    for name, fn in RETRIEVERS.items():
        ranks, timings = run(fn, questions)
        all_ranks[name] = ranks
        n = len(ranks)
        hit = lambda k: sum(1 for r in ranks if 0 < r <= k) / n
        mrr = sum(1 / r for r in ranks if r) / n
        rows.append([
            name,
            f"{hit(1):.2f}", f"{hit(3):.2f}", f"{hit(5):.2f}", f"{mrr:.3f}",
            f"{sum(timings) / n:.0f}", str(sum(1 for r in ranks if r == 0)),
        ])

    header = ["Retriever", "Hit@1", "Hit@3", "Hit@5", "MRR", "Mean ms", "Misses"]
    print(markdown_table(header, rows))

    # Which queries each retriever fixes or breaks, relative to the dense baseline.
    base_misses = {i for i, r in enumerate(all_ranks["v1 dense"]) if r == 0}
    print(f"\nagainst the v1 baseline ({len(base_misses)} misses):")
    for name in list(RETRIEVERS)[1:]:
        misses = {i for i, r in enumerate(all_ranks[name]) if r == 0}
        print(f"  {name}: rescued {len(base_misses - misses)}, "
              f"newly broke {len(misses - base_misses)}")


if __name__ == "__main__":
    main()
