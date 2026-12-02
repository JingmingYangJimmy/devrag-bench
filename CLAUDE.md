# DevRAG-Bench

A retrieval-strategy benchmark, not a chatbot. It measures how well three
retrieval architectures surface the correct StackOverflow answer out of a pile
of distractors, and reports Hit Rate@5, MRR and latency. Stage 1 calls no LLM
and trains nothing: every model is downloaded pre-trained and frozen.

Pipeline: `1_data.py` -> `2_index.py` -> `3_retrievers.py` -> `4_eval.py`
Run them in that order. There is no main.py; a wrapper would only re-run the
12-minute data build to reprint output the scripts already produce.

## Environment

- Always run `.venv/bin/python`, never the system `python3` (3.15, where torch
  has no wheels at all).
- The venv is Python 3.12 by necessity, not preference: this host is an Intel
  Mac (x86_64), torch ships no macOS x86_64 wheels past 2.2.2, and 3.13+
  resolves to unusable versions.
- Install with `uv pip install --python .venv/bin/python <pkg>`.
- Add `--dry-run` first to check a version set resolves before downloading it.
- No CUDA. This machine does expose MPS, and sentence-transformers selects it
  by default, so the scripts pin the device instead: `DEVICE` in `2_index.py`,
  overridable with `DEVRAG_DEVICE`. It defaults to cpu because MPS here runs out
  of memory on anything larger than bge-small, and because numbers measured on
  different devices cannot be compared. Never leave the device to the library.

## Benchmark integrity rules

Breaking any of these silently invalidates the results. They are not style
preferences.

1. `data/docs.json` holds answer text only. Never add the title or question
   body. The test queries are those questions verbatim, so indexing them leaks
   the answer, BM25 degenerates into string matching, and all three retrievers
   score near 100%.
2. One doc per `question_id`, keeping the highest-scored answer. If several
   answers to one question enter the corpus, the grader scores a retrieved
   duplicate as a miss, which penalizes the stronger retrievers most.
3. A retriever takes a query string and returns a ranked list of doc_ids. It
   never sees `qid`, `target_doc_id`, or anything else from `questions.json`.
4. Once `2_index.py` has embedded the corpus, treat `data/*.json` as frozen.
   Editing it invalidates the index and makes previously recorded scores
   incomparable. Regenerate everything or nothing.
5. Never tune filters, sampling or `top_k` to improve a number. A benchmark all
   three methods pass at ~100% has no discriminating power. Hit Rate@5 in the
   0.5-0.85 range is the goal; failures belong in `bad_cases.json` and are the
   most interesting output of the project.
6. Index `text` only. `doc_id` is a label, not content: pass it as Chroma's
   `ids` and keep it out of `documents`, and tokenize only `text` for BM25.
   Concatenating the id into the indexed string pollutes the vectors and the
   term statistics with a token no real query ever contains.

## Known limitations -- do not silently "fix" these

- Ground truth is the highest-voted answer, not the accepted one: this dataset
  carries no `is_accepted` field.
- Upvotes accumulate with age, so 2008 answers far outscore 2015 ones. Any
  time-decay reranking will fight this definition of ground truth, and may lower
  Hit Rate while improving real-world usefulness.
- The corpus is 3000 docs and 100 queries. Those sizes were set by a pilot
  measurement: at 300 docs the dense baseline scored Hit Rate@5 = 1.00, leaving
  no headroom. Do not shrink them back for speed. Real knowledge bases are still
  orders of magnitude larger, so these numbers stay optimistic.

Record limitations in README.md rather than papering over them.

## Code style

- English only in code, comments, docstrings and printed output; the repo is
  public.
- Comments explain non-obvious lines. Design rationale belongs in README.md, not
  inline.
- No factories, no deep inheritance, no premature abstraction. The author is
  learning; readability beats cleverness.
- Keep the numbered files decoupled: only `1_data.py` knows about HuggingFace.
  Everything downstream reads `data/*.json` and must not import `datasets`.

## Workflow

Build and verify one numbered file at a time, running it before moving on. Do
not generate several stages in one pass.
