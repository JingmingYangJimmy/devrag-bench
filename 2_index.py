import json
import os
import re
import shutil
import time

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Pinned rather than left to sentence-transformers, which picks MPS when this
# machine offers it. Measurements taken on different devices are not comparable,
# and MPS here runs out of memory on models larger than bge-small.
DEVICE = os.environ.get("DEVRAG_DEVICE", "cpu")
DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION = "devrag_docs"
BATCH_SIZE = 32


def load_docs():
    with open(os.path.join(DATA_DIR, "docs.json"), encoding="utf-8") as f:
        return json.load(f)


def load_model():
    return SentenceTransformer(MODEL_NAME, device=DEVICE)


WORD = re.compile(r"[A-Za-z0-9_]+")
IDENTIFIER_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+")


def tokenize(text):
    """Shared by the BM25 index and by BM25 queries -- they must match.

    Each identifier is emitted whole and split: ATSFontGetFileReference yields
    that term plus ats, font, get, file, reference. The whole form is rare and
    therefore carries high IDF when a query names it exactly; the parts let a
    query that says only "font" match at all. Keeping just one of the two is
    measurably worse than keeping both.
    """
    tokens = []
    for word in WORD.findall(text):
        tokens.append(word.lower())
        parts = [
            part.lower()
            for chunk in word.split("_")
            for part in IDENTIFIER_PART.findall(chunk)
        ]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def build_bm25(docs):
    """Return the BM25 index and the doc_ids in the same order."""
    return BM25Okapi([tokenize(d["text"]) for d in docs]), [d["doc_id"] for d in docs]


def build_vector_index(docs, model, rebuild=True):
    """Embed every document and store it in a persistent Chroma collection."""
    if rebuild and os.path.isdir(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    texts = [d["text"] for d in docs]
    embeddings = model.encode(
        texts, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True
    )

    collection.add(
        ids=[d["doc_id"] for d in docs],
        documents=texts,
        embeddings=embeddings.tolist(),
        # Chroma metadata values must be scalars, so the tag list is flattened
        # here. docs.json stays the source of truth for the structured form.
        metadatas=[
            {"score": d["score"], "date": d["date"], "tags": ",".join(d["tags"])}
            for d in docs
        ],
    )
    return collection


def load_vector_index():
    """Open the collection built by a previous run. Used by later stages."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(name=COLLECTION)


def main():
    docs = load_docs()
    print(f"{len(docs)} docs loaded from {DATA_DIR}/docs.json")

    t0 = time.perf_counter()
    model = load_model()
    print(f"model {MODEL_NAME} on {DEVICE}, loaded in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    collection = build_vector_index(docs, model)
    print(f"vector index: {collection.count()} docs -> {CHROMA_DIR}/ "
          f"in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    bm25, doc_ids = build_bm25(docs)
    vocab = len({w for d in docs for w in tokenize(d["text"])})
    print(f"bm25 index: {len(doc_ids)} docs, {vocab} unique terms, "
          f"avg length {bm25.avgdl:.0f} tokens, in {time.perf_counter() - t0:.2f}s")

    # Smoke test: the vector index should rank a hand-written query sensibly.
    probe = "how do I find the path of a font file on a mac"
    q = model.encode([probe], normalize_embeddings=True)
    hits = collection.query(query_embeddings=q.tolist(), n_results=3)
    print(f"\nprobe: {probe!r}")
    for doc_id, dist in zip(hits["ids"][0], hits["distances"][0]):
        print(f"  {doc_id}  cosine distance {dist:.3f}")


if __name__ == "__main__":
    main()
