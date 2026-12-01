"""Step 4 -- export the failures, with enough context to diagnose them.

The comparison table says how many queries each retriever missed. This writes
down which ones, and for each a few fields that usually identify the cause
without having to read the answer text:

  dense_rank / bm25_rank   where each arm placed the answer (0 = not in its
                           top 15). Both low means a semantic gap; only BM25
                           at 0 points at tokenization; only dense at 0 points
                           at the embedding.
  doc_tokens               length of the answer document
  pair_truncated           whether query + document overflow the reranker's
                           512-token window
  failure_type             not_in_candidates : recall never surfaced it
                           demoted           : it was in the candidates and
                                               the final ranking dropped it

Usage: python 4_eval.py
"""

import importlib.util
import json
import os

TOP_K = 5
DEPTH = 15
CE_WINDOW = 512
DATA_DIR = "data"
OUT_PATH = "bad_cases.json"
HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(filename):
    """Import a numbered step file, whose name is not a valid module name."""
    spec = importlib.util.spec_from_file_location(
        filename.replace(".", "_"), os.path.join(HERE, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank_in(doc_id, ranking):
    return ranking.index(doc_id) + 1 if doc_id in ranking else 0


def main():
    r = load_module("3_retrievers.py")
    s = r.state()
    tokenizer = r.get_cross_encoder().tokenizer

    with open(os.path.join(HERE, DATA_DIR, "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)

    report = {}
    for q in questions:
        target = q["target_doc_id"]
        # The two arms, and the candidate list the later stages work from.
        dense = r.dense_search(q["question"], DEPTH)
        lexical = r.bm25_search(q["question"], DEPTH)
        candidates = r.rrf_fuse([dense, lexical])[:DEPTH]

        q_tokens = len(tokenizer.encode(q["question"], add_special_tokens=False))
        doc_tokens = len(tokenizer.encode(s.text_by_id[target], add_special_tokens=False))

        shared = {
            "qid": q["qid"],
            "query": q["question"][:300],
            "target_doc_id": target,
            "target_text": s.text_by_id[target][:400],
            "dense_rank": rank_in(target, dense),
            "bm25_rank": rank_in(target, lexical),
            "candidate_rank": rank_in(target, candidates),
            "doc_tokens": doc_tokens,
            "pair_truncated": q_tokens + doc_tokens + 3 > CE_WINDOW,
        }

        for name, fn in r.RETRIEVERS.items():
            retrieved = fn(q["question"], top_k=TOP_K)
            if target in retrieved:
                continue
            case = dict(shared)
            case["failure_type"] = (
                "not_in_candidates" if shared["candidate_rank"] == 0 else "demoted"
            )
            case["retrieved"] = retrieved
            case["retrieved_preview"] = [s.text_by_id[d][:120] for d in retrieved]
            report.setdefault(name, []).append(case)

    with open(os.path.join(HERE, OUT_PATH), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"{OUT_PATH}: {sum(len(v) for v in report.values())} failures\n")
    for name, cases in report.items():
        kinds = {}
        for c in cases:
            kinds[c["failure_type"]] = kinds.get(c["failure_type"], 0) + 1
        bm25_blind = sum(1 for c in cases if c["bm25_rank"] == 0)
        dense_blind = sum(1 for c in cases if c["dense_rank"] == 0)
        both_blind = sum(1 for c in cases if c["bm25_rank"] == 0 and c["dense_rank"] == 0)
        truncated = sum(1 for c in cases if c["pair_truncated"])
        print(f"{name}: {len(cases)} missed  "
              f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))})")
        print(f"    bm25 blind {bm25_blind}   dense blind {dense_blind}   "
              f"both blind {both_blind}   pair truncated {truncated}")

    # Queries no retriever answered: the floor of this corpus.
    missed_by_all = set.intersection(
        *({c["qid"] for c in cases} for cases in report.values())
    ) if report else set()
    print(f"\nmissed by every retriever: {len(missed_by_all)}")


if __name__ == "__main__":
    main()
