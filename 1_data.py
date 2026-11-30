import html
import json
import os
import re

from datasets import load_dataset

DATASET_NAME = "koutch/stackoverflow_python"
N_DOCS = 3000
N_QUESTIONS = 100
N_SHARDS = 5
MIN_ANSWER_SCORE = 1
MIN_TEXT_LEN = 120
MAX_TEXT_LEN = 2500
SCAN_LIMIT_PER_SHARD = 60000
QUERY_BODY_CHARS = 600  # 0 = title only
DATA_DIR = "data"


def clean_html(raw: str) -> str:
    """Strip HTML tags, unescape entities, collapse whitespace."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    text = re.sub(r"</(p|div|li|pre|blockquote|h[1-6])>", "\n", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def parse_row(row):
    """Return the cleaned fields of a usable row, or None to drop it."""
    score = row.get("answer_score") or 0
    if score < MIN_ANSWER_SCORE:
        return None

    answer = clean_html(row.get("answer_body") or "")
    if not (MIN_TEXT_LEN <= len(answer) <= MAX_TEXT_LEN * 4):
        return None

    title = (row.get("title") or "").strip()
    body = clean_html(row.get("question_body") or "")
    if not title or len(body) < 30:
        return None

    return {
        "title": title,
        "question_body": body,
        "answer": answer[:MAX_TEXT_LEN],
        "answer_score": score,
        "date": str(row.get("answer_date") or ""),
        "tags": [t for t in (row.get("tags") or []) if t],
    }


def collect_from_shard(shard, quota):
    """5 section each, so no time relationship"""
    best = {}
    for i, row in enumerate(shard):
        if i >= SCAN_LIMIT_PER_SHARD or len(best) >= quota * 2:
            break

        pair = parse_row(row)
        if pair is None:
            continue

        qid = row["question_id"]
        if qid in best and best[qid]["answer_score"] >= pair["answer_score"]:
            continue

        best[qid] = pair

    return list(best.values())[:quota]


def collect_pairs():
    """Stratified sample: an equal share of docs from each time period."""
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)

    base, extra = divmod(N_DOCS, N_SHARDS)
    pairs = []
    for s in range(N_SHARDS):
        quota = base + (1 if s < extra else 0)
        got = collect_from_shard(ds.shard(num_shards=N_SHARDS, index=s), quota)
        dates = sorted(p["date"][:10] for p in got if p["date"])
        span = f"{dates[0]} .. {dates[-1]}" if dates else "no dates"
        print(f"  shard {s}: {len(got)} pairs  ({span})")
        pairs.extend(got)

    return pairs


def build_docs(pairs):
    """Answers only: the corpus must not contain the queries."""
    return [
        {
            "doc_id": f"doc_{idx:04d}",
            "text": p["answer"],
            "score": p["answer_score"],  # unused until stage-2 reranking
            "date": p["date"],
            "tags": p["tags"],
        }
        for idx, p in enumerate(pairs)
    ]


def build_questions(pairs, docs):
    """Sample queries evenly across the corpus and record the answer key."""
    step = max(1, len(docs) // N_QUESTIONS)
    picked = list(range(0, len(docs), step))[:N_QUESTIONS]

    questions = []
    for n, i in enumerate(picked):
        p = pairs[i]
        query = f"{p['title']}\n{p['question_body'][:QUERY_BODY_CHARS]}".strip()
        questions.append({
            "qid": f"q_{n:03d}",
            "question": query,
            "target_doc_id": docs[i]["doc_id"],
        })
    return questions


def preview(docs, questions):
    q0 = questions[0]
    d0 = next(d for d in docs if d["doc_id"] == q0["target_doc_id"])
    print(f"\n[QUERY] {q0['qid']} -> answer key {q0['target_doc_id']}")
    print("-" * 64)
    print(q0["question"][:500])
    print(f"\n[GROUND TRUTH] {d0['doc_id']} (score {d0['score']}, {d0['date'][:10]})")
    print("-" * 64)
    print(d0["text"][:500])
    print("-" * 64)
    print("Check: no HTML tags, no &gt;/&amp; entities, and the ground-truth")
    print("text must not repeat the query verbatim (that would leak the answer).")


def main():
    print(f"Loading {DATASET_NAME} ...")
    pairs = collect_pairs()
    if len(pairs) < N_DOCS:
        raise RuntimeError(
            f"collected {len(pairs)} pairs, expected {N_DOCS}. A shard hit "
            f"SCAN_LIMIT_PER_SHARD before filling its quota; raise it or loosen "
            f"the filters. Running on a smaller corpus would silently change the "
            f"number of distractors and make scores incomparable."
        )

    docs = build_docs(pairs)
    questions = build_questions(pairs, docs)

    os.makedirs(DATA_DIR, exist_ok=True)
    for name, obj in [("docs.json", docs), ("questions.json", questions)]:
        with open(os.path.join(DATA_DIR, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    print(f"\n{len(docs)} docs, {len(questions)} queries -> {DATA_DIR}/")
    preview(docs, questions)


if __name__ == "__main__":
    main()
