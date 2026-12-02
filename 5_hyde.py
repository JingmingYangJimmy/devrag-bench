"""Step 5 -- HyDE: search with a hypothetical answer instead of the question.

Every failure in step 3 pointed at the same thing: the corpus holds answers
only, and an answer rarely repeats the words of the question it answers. HyDE
attacks that gap from the other side. Instead of changing the corpus, it asks a
language model to write the answer the question deserves, and searches with
that -- text written in the vocabulary of solutions, matched against documents
written in the vocabulary of solutions.

Unlike the other steps this one calls a paid API, which is why it is separate:
scripts 1 to 4 stay runnable with no account. Generations are cached in
data/hyde_answers.json, so a re-run costs nothing.

Needs OPENAI_API_KEY, read from the environment or from a .env file.

Usage: python 5_hyde.py
"""

import importlib.util
import json
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor

MODEL = "gpt-4o-mini"
WORKERS = 8
MAX_TOKENS = 300
DATA_DIR = "data"
CACHE_PATH = os.path.join(DATA_DIR, "hyde_answers.json")
HERE = os.path.dirname(os.path.abspath(__file__))

# The corpus is terse, code-heavy and never restates the question. The
# hypothetical answer has to look like that to be a useful search key.
PROMPT = (
    "Write a short StackOverflow answer to this Python question. Give the "
    "solution directly: code, API and module names, and at most two sentences "
    "of prose. Do not restate the question and do not add preamble.\n\n"
)


def load_dotenv():
    path = pathlib.Path(HERE) / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def load_module(filename):
    spec = importlib.util.spec_from_file_location(
        filename.replace(".", "_"), os.path.join(HERE, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate(questions):
    """One hypothetical answer per question, cached on disk."""
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)

    todo = [q for q in questions if q["qid"] not in cache]
    if todo:
        load_dotenv()
        from openai import OpenAI

        client = OpenAI()
        print(f"generating {len(todo)} hypothetical answers with {MODEL} ...")

        def one(q):
            reply = client.chat.completions.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": PROMPT + q["question"]}],
            )
            return q["qid"], reply.choices[0].message.content.strip()

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for qid, text in pool.map(one, todo):
                cache[qid] = text

        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    else:
        print(f"using {len(cache)} cached answers from {CACHE_PATH}")
    return cache


def score(r, questions, query_of, label, rows):
    ranks = []
    for q in questions:
        text = query_of(q)
        dense = r.dense_search(text, 15)
        lexical = r.bm25_search(text, 15)
        for name, ranking in [("v1 dense", dense),
                              ("v2 hybrid", r.rrf_fuse([dense, lexical]))]:
            top = ranking[:5]
            t = q["target_doc_id"]
            ranks.append((name, top.index(t) + 1 if t in top else 0))

    for name in ("v1 dense", "v2 hybrid"):
        got = [v for n, v in ranks if n == name]
        n = len(got)
        hit = lambda k: sum(1 for x in got if 0 < x <= k) / n
        rows.append([
            label, name, f"{hit(1):.2f}", f"{hit(3):.2f}", f"{hit(5):.2f}",
            f"{sum(1 / x for x in got if x) / n:.3f}",
            str(sum(1 for x in got if x == 0)),
        ])


def table(header, rows):
    widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    line = lambda cells: "| " + " | ".join(
        str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), rule] + [line(row) for row in rows])


def main():
    r = load_module("3_retrievers.py")
    with open(os.path.join(HERE, DATA_DIR, "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)

    hyde = generate(questions)

    rows = []
    score(r, questions, lambda q: q["question"], "question (baseline)", rows)
    score(r, questions, lambda q: hyde[q["qid"]], "hypothetical answer", rows)
    score(r, questions, lambda q: q["question"] + "\n" + hyde[q["qid"]],
          "question + answer", rows)

    print()
    print(table(["Query text", "Retriever", "Hit@1", "Hit@3", "Hit@5", "MRR", "Misses"],
                rows))

    sample = questions[0]
    print(f"\nsample generation for {sample['qid']}:")
    print(f"  question: {sample['question'].splitlines()[0]}")
    print(f"  generated: {hyde[sample['qid']][:300]}")


if __name__ == "__main__":
    main()
