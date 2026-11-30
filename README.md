# DevRAG-Bench

A benchmark that measures how well different retrieval architectures find the
right answer to a programming question, out of a corpus of plausible-looking
wrong ones.

It is not a chatbot. Stage 1 generates no text and trains nothing: every model
is downloaded pre-trained and frozen. The deliverable is a table.

## The problem

When a developer hits an error, the official docs are often too terse and the
community answers are a mix of solutions, outdated workarounds and noise. A RAG
system over that content lives or dies on retrieval: if the right answer is not
in the handful of documents handed to the model, no amount of prompting
recovers it. Retrieval quality is the ceiling of the whole system.

Which retrieval architecture actually performs best on real developer Q&A is an
empirical question, so this measures it.

## Results

Corpus of 3,000 documents, 100 queries, CPU only.

| Retriever | Hit Rate@5 | MRR | Mean latency |
|---|---|---|---|
| v1 dense vector | 0.83 | 0.712 | TODO |
| v2 hybrid (dense + BM25, RRF) | TODO | TODO | TODO |
| v3 hybrid + cross-encoder rerank | TODO | TODO | TODO |

Only the dense baseline is measured so far; stages 3 and 4 are unimplemented.
Its full rank profile: Hit@1 0.63, Hit@3 0.78, Hit@5 0.83, MRR 0.712. Of the
100 queries, 63 place the correct document first, 20 place it between second
and fifth, and 13 miss the top ten entirely. Those 13 are where hybrid search
and reranking have something to prove.

## Experiment design

3,000 StackOverflow Python answers form the corpus. 100 of the questions those
answers belong to become the test queries, and the grader knows which document
answers each one. A retriever receives a query string and returns a ranked list
of five document ids; the grader compares those ids against the answer key.

Five decisions shape whether the resulting numbers mean anything.

**The corpus holds answers only.** The test queries are the stored questions
verbatim, so indexing the question text alongside its answer would let BM25 find
the document by string overlap alone. Every retriever would score near 100% and
the benchmark would have no discriminating power. Indexing answers only also
matches what a real knowledge base looks like: manuals, API docs and changelogs
come with no paired question, so a retriever must bridge the gap between how a
problem is described and how a solution is written.

**One answer per question.** StackOverflow questions carry several answers.
Keeping more than one puts two equally correct documents in the corpus, and
since grading compares ids as exact strings, retrieving the duplicate counts as
a miss. That penalty is systematic rather than random, and it falls hardest on
the retrievers that are good at surfacing relevant content. Only the
highest-scored answer per `question_id` survives.

**2,900 of the 3,000 documents are never the answer to anything.** They are the
distractors, and they are what makes the task hard. A corpus containing only the
100 correct answers would be solved by chance most of the time and by any
semantic method essentially always.

**The corpus is stratified over time.** The dataset is ordered chronologically
and ships as five shards. Reading it sequentially yields a corpus that is almost
entirely 2008 posts. Sampling 600 pairs from each shard instead spans 2008 to
2016, which keeps the planned time-decay experiments meaningful.

**The corpus size was set by a pilot measurement, not by guesswork.** A first
build used 300 documents and 30 queries. The dense baseline scored Hit Rate@5 =
1.00 on it: every correct document was already in the top five, so hybrid search
and reranking had no room to show any difference, and 30 queries could not
resolve anything finer than three percentage points. Scaling to 3,000 documents
and 100 queries brought the baseline to 0.83 and restored the benchmark's
ability to separate the three architectures. Running that pilot before writing
the retrievers cost a few minutes and avoided publishing a table of three
identical perfect scores.

Leakage is prevented structurally rather than by convention: a retriever's
signature is `search(query: str, top_k: int) -> list[str]`, so it never receives
`qid`, `target_doc_id`, or anything else the grader holds.

## Data

[`koutch/stackoverflow_python`](https://huggingface.co/datasets/koutch/stackoverflow_python)
-- 987,122 question-answer rows, public, no authentication required. Bodies are
HTML and are stripped to plain text; answers are capped at 2,500 characters and
queries at 600.

The generated corpus is not committed. `1_data.py` rebuilds it deterministically
and redistributing scraped Q&A content would raise licensing questions.

## Running it

The host is an Intel Mac, where torch ships no wheels past 2.2.2 and Python 3.13
and later resolve to unusable versions, so the environment is pinned to 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python 1_data.py
.venv/bin/python 2_index.py
```

`1_data.py` writes `data/docs.json` (3,000 documents) and `data/questions.json`
(100 queries with answer keys), then prints one query and its ground-truth
document so the cleaning can be checked by eye. It takes about 12 minutes,
almost all of it scanning and cleaning raw rows.

`2_index.py` embeds the corpus into `chroma_db/` (about a minute on CPU), builds
the BM25 index, and runs a probe query so a mis-built index is visible
immediately. Later stages reopen that collection instead of rebuilding it.

The pinned versions in `requirements.txt` are not cosmetic. Resolvers accept
looser combinations that then fail at import time, so the file records a set
verified to actually run.

## Status

- [x] `1_data.py` -- corpus and question set
- [x] `2_index.py` -- ChromaDB vector index and BM25 index
- [ ] `3_retrievers.py` -- the three retrievers
- [ ] `4_eval.py` -- Hit Rate@5, MRR, latency, `bad_cases.json`
- [ ] `main.py` -- run everything, print the comparison table

Planned next: replace the data source with GitHub Discussions or live
StackOverflow, add score-based and time-decay reranking, and add doc2query and
HyDE as further retrievers.

## Known limitations

**Ground truth is the highest-voted answer, not the accepted one.** This dataset
carries no `is_accepted` field. The two often disagree: the top-voted answer
tends to be the general explanation, while the accepted one is whatever solved
the asker's specific problem. This introduces a bias no change of retriever can
remove.

**Votes accumulate with age.** Answers from 2008 in this corpus score 12 to 29;
answers from 2015 score 1 to 2. Both the relevance signal and the popularity
signal therefore lean toward older content. Any time-decay reranking will fight
the ground-truth definition above, and may lower Hit Rate while improving
real-world usefulness -- which means evaluating time decay properly requires a
different ground truth, not just a different retriever.

**Test-set contamination is likely.** `bge-small-en-v1.5` was almost certainly
pre-trained on data that includes StackOverflow, so the model may recognise
these pairs rather than reason about them. Absolute scores are therefore
optimistic. The comparison between retrievers remains valid, since all three use
the same models and the same corpus.

**The corpus is 3,000 documents.** Real knowledge bases are orders of magnitude
larger, and distractor density grows with size, so these Hit Rate figures are
optimistic in the same direction. The move from 300 to 3,000 documents dropped
the dense baseline from 1.00 to 0.83, which suggests the curve is still steep;
measuring how scores decay as the corpus keeps growing would be a more honest
claim than any single number here.

**The content stops in 2016.** Nothing here covers modern Python, so conclusions
about retrieval over current library documentation do not follow directly.

**Truncation discards content.** Answers are cut at 2,500 characters and queries
at 600. If the matching passage sits past the cut, no retriever can find it.

**The BM25 tokenizer is deliberately simple.** It lowercases and keeps runs of
letters, digits and underscores, so `-1` and `1` collapse together and
`ATSFontGetFileReference` stays one token that a search for `ATSFont` will not
match. Whether this costs anything measurable should be read off `bad_cases.json`
rather than assumed.

**Latency figures are CPU figures**, measured on an Intel Mac with no CUDA or
MPS. They are meaningful relative to each other and not as production numbers.
