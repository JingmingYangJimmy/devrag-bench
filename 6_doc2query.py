"""Step 6 -- doc2query: give every answer the questions it answers.

HyDE attacked the question-answer vocabulary gap from the query side and lost,
partly because inventing an answer to an unfamiliar question goes wrong.
doc2query attacks the same gap from the corpus side, where the generation is
easier: the answer is in front of the model, and it only has to say what the
answer answers. Those generated questions are prepended to the document, so a
real question can match question-shaped text.

One caveat shapes how the result must be read. The test queries are the real
StackOverflow questions these answers belong to. A generated question that
lands close to the real one makes retrieval easier in a way that would not
transfer to a genuinely unseen query, so this script also measures how much
the generated questions overlap the real ones, against a random-document
control.

Writes data/docs_doc2query.json and a separate Chroma collection, leaving the
original corpus and index untouched.

Needs OPENAI_API_KEY. Usage: python 6_doc2query.py
"""

import importlib.util
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

MODEL = "gpt-4o-mini"
WORKERS = 16
N_QUESTIONS_PER_DOC = 3
MAX_TOKENS = 120
DEPTH = 15
TOP_K = 5
DATA_DIR = "data"
CACHE_PATH = os.path.join(DATA_DIR, "doc2query.json")
AUGMENTED_PATH = os.path.join(DATA_DIR, "docs_doc2query.json")
COLLECTION = "devrag_doc2query"
HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT = (
    f"Below is an answer from StackOverflow. Write {N_QUESTIONS_PER_DOC} short, "
    "distinct questions that this answer would answer. One per line, no "
    "numbering, no preamble.\n\n"
)


def load_module(filename):
    spec = importlib.util.spec_from_file_location(
        filename.replace(".", "_"), os.path.join(HERE, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(docs, hyde):
    """Questions per doc_id, cached on disk; 3000 calls is not free twice."""
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)

    todo = [d for d in docs if d["doc_id"] not in cache]
    if not todo:
        print(f"using {len(cache)} cached generations from {CACHE_PATH}")
        return cache

    hyde.load_dotenv()
    from openai import OpenAI

    client = OpenAI()
    print(f"generating questions for {len(todo)} docs with {MODEL} ...", flush=True)

    def one(d):
        reply = client.chat.completions.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": PROMPT + d["text"][:2000]}],
        )
        lines = [ln.strip(" -*\t") for ln in
                 reply.choices[0].message.content.strip().splitlines()]
        return d["doc_id"], [ln for ln in lines if ln][:N_QUESTIONS_PER_DOC]

    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for doc_id, questions in pool.map(one, todo):
            cache[doc_id] = questions
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{len(todo)}", flush=True)
                with open(CACHE_PATH, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=2)

    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    return cache


def build_index(docs, model, idx):
    """A second collection; the original index is left alone."""
    client = chromadb.PersistentClient(path=idx.CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, batch_size=32, normalize_embeddings=True,
                              show_progress_bar=False)
    collection.add(ids=[d["doc_id"] for d in docs], documents=texts,
                   embeddings=embeddings.tolist())
    return collection


def measure(questions, collection, model, bm25, doc_ids, rrf_fuse, tokenize, label, rows):
    per_retriever = {"v1 dense": [], "v2 hybrid": []}
    for q in questions:
        vec = model.encode([q["question"]], normalize_embeddings=True)
        dense = collection.query(query_embeddings=vec.tolist(),
                                 n_results=DEPTH)["ids"][0]
        scores = bm25.get_scores(tokenize(q["question"]))
        lexical = [doc_ids[i] for i in np.argsort(scores)[::-1][:DEPTH]]
        for name, ranking in [("v1 dense", dense),
                              ("v2 hybrid", rrf_fuse([dense, lexical]))]:
            top = ranking[:TOP_K]
            t = q["target_doc_id"]
            per_retriever[name].append(top.index(t) + 1 if t in top else 0)

    for name, ranks in per_retriever.items():
        n = len(ranks)
        hit = lambda k: sum(1 for x in ranks if 0 < x <= k) / n
        rows.append([label, name, f"{hit(1):.2f}", f"{hit(3):.2f}", f"{hit(5):.2f}",
                     f"{sum(1 / x for x in ranks if x) / n:.3f}",
                     str(sum(1 for x in ranks if x == 0))])


def overlap(a, b):
    """Jaccard over word sets -- how much two questions say the same thing."""
    wa = set(re.findall(r"[a-z0-9]+", a.lower()))
    wb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def leakage(questions, cache):
    """Generated questions vs the real query, against a random-doc control."""
    rng = random.Random(0)
    doc_ids = list(cache)
    matched, control = [], []
    for q in questions:
        real = q["question"].splitlines()[0]
        best = max((overlap(real, g) for g in cache.get(q["target_doc_id"], [])),
                   default=0.0)
        other = rng.choice([d for d in doc_ids if d != q["target_doc_id"]])
        ctrl = max((overlap(real, g) for g in cache.get(other, [])), default=0.0)
        matched.append(best)
        control.append(ctrl)
    return float(np.median(matched)), float(np.median(control))


def table(header, rows):
    widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    line = lambda cells: "| " + " | ".join(
        str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    return "\n".join([line(header),
                      "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
                     + [line(r) for r in rows])


def main():
    idx = load_module("2_index.py")
    ret = load_module("3_retrievers.py")
    hyde = load_module("5_hyde.py")

    docs = idx.load_docs()
    with open(os.path.join(HERE, DATA_DIR, "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)

    cache = generate(docs, hyde)

    augmented = [
        {**d, "text": "\n".join(cache.get(d["doc_id"], [])) + "\n\n" + d["text"]}
        for d in docs
    ]
    with open(os.path.join(HERE, AUGMENTED_PATH), "w", encoding="utf-8") as f:
        json.dump(augmented, f, ensure_ascii=False, indent=2)
    print(f"wrote {AUGMENTED_PATH}")

    model = idx.load_model()
    rows = []
    for label, corpus in [("answers only (baseline)", docs),
                          ("answers + generated questions", augmented)]:
        collection = (idx.load_vector_index() if corpus is docs
                      else build_index(corpus, model, idx))
        bm25, doc_ids = idx.build_bm25(corpus)
        measure(questions, collection, model, bm25, doc_ids,
                ret.rrf_fuse, idx.tokenize, label, rows)

    print()
    print(table(["Corpus", "Retriever", "Hit@1", "Hit@3", "Hit@5", "MRR", "Misses"],
                rows))

    matched, control = leakage(questions, cache)
    print(f"\nleakage check -- word overlap with the real question title")
    print(f"  generated for the answer's own doc : {matched:.3f} (median)")
    print(f"  generated for a random doc         : {control:.3f} (median)")

    sample = docs[0]["doc_id"]
    print(f"\nsample generation for {sample}:")
    for g in cache.get(sample, []):
        print(f"  - {g}")


if __name__ == "__main__":
    main()
