# DevRAG-Bench

Six changes to a hybrid retrieval baseline, measured on 3,000 StackOverflow
Python answers. Four made it worse or changed nothing.

The six: reranking by cross-encoder score, reranking fused with the baseline
ranking instead of replacing it, splitting identifiers in the BM25 tokenizer,
HyDE, a larger embedding model, and doc2query. The baseline itself -- dense
retrieval plus BM25 -- is the `v2 hybrid` row below, two points of Hit@5 above
dense alone.

## What it found

**Reranking, the stage most RAG guides add next, cost 21 points of Hit@5.**
Not a misconfiguration: two independently trained cross-encoders, each tried
both ways of combining with the retriever it was meant to improve. None of the
four beat leaving it out. [Details](#reranking-made-retrieval-worse-with-both-rerankers-tried)

**HyDE cost 4 points.** Replacing the query with an LLM-written hypothetical
answer loses more real signal than the invented text adds, because these
queries are already whole forum posts rather than search phrases.
[Details](#hyde-searching-with-an-invented-answer)

**Two things worked, and stopped at the same number.** A larger encoder and
doc2query each lifted Hit@5 from 0.85 to 0.89 by unrelated routes. doc2query's
gain is entirely in the BM25 arm -- dense retrieval alone does not improve at
all. [Details](#doc2query-giving-every-answer-the-questions-it-answers)

**The ceiling is the ground truth, not the retriever.** Of the eleven queries
that still fail, seven are not retrieval failures: five have other documents
that answer them as well as the key does, and two have keys that are links
rather than answers. Every Hit Rate here is a lower bound.
[Details](#reading-the-eleven-failures-that-survive)

**The first version of this benchmark could not have shown any of it.** At 300
documents the dense baseline already scored a perfect Hit@5, leaving no room
for any method to differ. Finding that out cost a few minutes and saved
publishing a table of identical perfect scores.
[Details](#experiment-design)

## Results

Corpus of 3,000 documents, 100 queries, top 5 retrieved, CPU only.

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR   | Mean ms | Misses |
|-----------|-------|-------|-------|-------|---------|--------|
| v1 dense  | 0.63  | 0.78  | 0.83  | 0.707 | 38      | 17     |
| v2 hybrid | 0.69  | 0.83  | 0.85  | 0.756 | 103     | 15     |
| v3 rerank | 0.31  | 0.49  | 0.64  | 0.420 | 2002    | 36     |

Measured against the dense baseline's 17 misses, v2 rescues 6 and breaks 4,
while v3 rescues 5 and breaks 24.

The latency column was withheld in an earlier version of this file, because v1
timed slower than the v2 that strictly contains it. The cause was the device:
sentence-transformers was selecting MPS, and its scheduling made the figures
incoherent. With the device pinned they order as the work does -- 38 ms for one
embedding and a vector search, 103 ms once BM25 and fusion are added, 2002 ms
once fifteen cross-encoder passes are.

### Hybrid search helps a little, and costs a lot

Fusing BM25 into the dense results is worth two points of Hit@5 and 0.049 of
MRR. The extra arm nearly triples query time, 38 ms to 103 ms. Whether two
points justify that is a decision a latency budget makes, not a benchmark --
but without the benchmark the question cannot even be posed.

### Reranking made retrieval worse, with both rerankers tried

The expected result was that a cross-encoder would improve the ranking. It did
the opposite: Hit@5 fell from 0.85 to 0.64, and 24 queries the baseline already
answered dropped out of the top five.

The obvious explanation was the model. `ms-marco-MiniLM-L-6-v2` is the default
reranker in most RAG tutorials, and it is trained on Bing search logs: short
conversational queries against prose passages. Swapping in
`BAAI/bge-reranker-base`, a reranker from the same lab as the embedding model
and trained on broader retrieval data, settles that:

| Reranker                | Hit@1 | Hit@3 | Hit@5 | MRR   | Mean ms | Misses |
|-------------------------|-------|-------|-------|-------|---------|--------|
| (no reranking -- v2)    | 0.69  | 0.83  | 0.85  | 0.756 | --      | 15     |
| ms-marco-MiniLM-L-6-v2  | 0.31  | 0.49  | 0.64  | 0.420 | 231     | 36     |
| bge-reranker-base       | 0.27  | 0.47  | 0.62  | 0.394 | 1249    | 38     |

The larger, broader-trained model is marginally worse and five times slower.
The explanation was not the model.

The second suspect was the combination rule. v3 ranks by cross-encoder score
alone, discarding the hybrid ordering, so one bad judgement can drop a document
the hybrid stage had placed first. Fusing the two rankings with RRF instead,
which lets the reranker adjust an ordering without overturning it, is the
standard fix:

| Combination                      | Hit@1 | Hit@3 | Hit@5 | MRR   | Misses |
|----------------------------------|-------|-------|-------|-------|--------|
| no reranking (v2)                | 0.69  | 0.83  | 0.85  | 0.756 | 15     |
| replace, ms-marco                | 0.31  | 0.49  | 0.64  | 0.420 | 36     |
| RRF fuse, ms-marco               | 0.49  | 0.72  | 0.82  | 0.617 | 18     |
| replace, bge-reranker-base       | 0.27  | 0.47  | 0.62  | 0.394 | 38     |
| RRF fuse, bge-reranker-base      | 0.54  | 0.72  | 0.85  | 0.646 | 15     |

Fusion repairs the damage without producing a gain. The best configuration,
bge fused, matches the hybrid on Hit@5 and on the number of queries missed, and
is 15 points worse at Hit@1 and 0.11 worse at MRR, for an extra 1.2 seconds per
query. Equal-weight fusion between a ranking that scores 0.85 and one that
scores 0.62 lands in between, which is what it is built to do.

Across four configurations -- two rerankers, each replacing and fusing -- none
beats not reranking at all.

What was ruled out, in order:

- **Not recall.** 93 of the 100 answer keys are present in the 15 candidates
  handed to the reranker. Both models receive a list good enough to score 0.93
  and return one that scores 0.63.
- **Not query length.** Feeding the reranker the question title alone instead
  of the full query scores 0.58, slightly worse.
- **Not model choice.** Two independently trained rerankers land within two
  points of each other.

- **Not truncation either.** Cross-encoders read query and document in one
  512-token window, and 36% of candidate pairs overflow it, which looked like
  a plausible culprit. Exporting the failures settles it: of the 36 queries
  the reranker misses, only 4 involve an answer document that overflows. Most
  of the truncated pairs belong to queries it answers correctly.

What remains, stated as explanation rather than proof:

- **The corpus is adversarial for cross-encoders.** Rerankers are trained on
  passages that restate the query's subject. This corpus holds answers only,
  by design, and an answer often names none of the terms the question uses.
  The decision that makes retrieval realistic is the same one that makes
  reranking hard.
- **Not the combination rule either**, though it is a real flaw. v3 ranks by
  cross-encoder score alone and discards the hybrid ordering; fusing the two
  instead recovers most of the loss, as the table above shows, and still does
  not beat leaving the reranker out.

The conclusion is about these two models on this corpus: reranking cost 20
points of Hit@5 and between 3x and 15x the latency, and no configuration tried
recovered it.

### Where the failures actually are

`4_eval.py` exports every miss with the rank each arm gave the answer, so the
failures can be counted rather than guessed at.

| Retriever | Missed | Never in candidates | Dropped from top 5 | BM25 blind | Dense blind |
|-----------|--------|---------------------|--------------------|------------|-------------|
| v1 dense  | 17     | 7                   | 10                 | 9          | 11          |
| v2 hybrid | 15     | 7                   | 8                  | 13         | 7           |
| v3 rerank | 36     | 7                   | 29                 | 13         | 8           |

Three things fall out of this.

**BM25 is the weaker arm of the hybrid.** On 13 of the 15 queries v2 misses,
BM25 never surfaced the answer at all, against 7 for the dense side. The
obvious suspect was tokenization: the tokenizer kept `ATSFontGetFileReference`
as one term, so a query naming `ATSFont` could not match it.

Splitting identifiers was tested, and the result is worth stating precisely.
Emitting each identifier whole *and* split -- `atsfontgetfilereference` plus
`ats`, `font`, `get`, `file`, `reference` -- raised Hit@1 from 0.67 to 0.69,
Hit@3 from 0.80 to 0.83 and MRR from 0.742 to 0.756. It changed Hit@5 and the
15 misses not at all, and BM25 is still blind on 13 of them.

So tokenization was worth fixing, and was not the cause of the failures.
Splitting improves where an already-findable document ranks; it does not make
an unfindable one findable. Emitting only the parts and dropping the whole
identifier performs worse than keeping both: the full form is rare, and BM25
rewards rare terms.

**Seven queries never enter the candidate list, for any retriever.** No
reordering can recover them; they are the recall floor of this corpus. Nine are
missed by all three retrievers outright.

**v3's losses are demotions, not recall failures.** Twenty-nine of its 36
misses were present in the candidates it was given and were ranked out of the
top five.

### A larger embedding model is the only change that moved Hit@5

Everything above adjusts how results are combined or reordered. Swapping the
embedding model changes what can be found at all. Measured on the same corpus
and queries, with the BM25 arm and the fusion unchanged:

| Embedding model       | Retriever | Hit@1 | Hit@3 | Hit@5 | MRR   | Misses | dim |
|-----------------------|-----------|-------|-------|-------|-------|--------|-----|
| bge-small-en-v1.5     | v1 dense  | 0.63  | 0.78  | 0.83  | 0.707 | 17     | 384 |
| bge-small-en-v1.5     | v2 hybrid | 0.69  | 0.83  | 0.85  | 0.756 | 15     | 384 |
| bge-base-en-v1.5      | v1 dense  | 0.70  | 0.83  | 0.85  | 0.763 | 15     | 768 |
| bge-base-en-v1.5      | v2 hybrid | 0.73  | 0.85  | 0.89  | 0.794 | 11     | 768 |

Four of the fifteen queries the hybrid missed were not missing context or badly
ranked: a larger encoder simply finds them. Two details are worth stating.
Dense retrieval with bge-base alone scores what the hybrid scores with
bge-small, so a better encoder is worth about as much here as adding a whole
BM25 arm. And eleven queries survive the upgrade, which is the population any
further work has to address.

The default stays bge-small. Every other table in this file was measured with
it, and swapping the encoder would require re-running all of them to keep the
comparisons honest; the result is recorded here as an experiment rather than
folded in silently.

### HyDE: searching with an invented answer

Every reranking result pointed at the same gap -- the corpus holds answers, the
queries are questions, and the two share little vocabulary. HyDE attacks that
from the query side: ask a language model to write the answer the question
deserves, then search with that text instead. The invented answer does not have
to be correct; it only has to be written in the language of answers.

`5_hyde.py` generates one hypothetical answer per query with `gpt-4o-mini` and
measures three query texts against the same index.

| Query text          | Retriever | Hit@1 | Hit@3 | Hit@5 | MRR   | Misses |
|---------------------|-----------|-------|-------|-------|-------|--------|
| question (baseline) | v1 dense  | 0.63  | 0.78  | 0.83  | 0.707 | 17     |
| question (baseline) | v2 hybrid | 0.69  | 0.83  | 0.85  | 0.756 | 15     |
| hypothetical answer | v1 dense  | 0.66  | 0.80  | 0.81  | 0.724 | 19     |
| hypothetical answer | v2 hybrid | 0.64  | 0.79  | 0.81  | 0.711 | 19     |
| question + answer   | v1 dense  | 0.68  | 0.83  | 0.84  | 0.751 | 16     |
| question + answer   | v2 hybrid | 0.70  | 0.83  | 0.86  | 0.765 | 14     |

HyDE as usually described -- replace the query with the generated answer --
costs four points of Hit@5 and four more misses. Concatenating instead of
replacing gains one point over the baseline, which at 100 queries is one
question and therefore noise, not evidence.

The reason is visible in a single generation. For the font question, the model
invents `CoreFoundation.CFFontCreateWithName`, a call that does not exist; the
real answer uses `ATSFontGetFileReference` in a different framework. What the
invented text does share with the real answer is `ctypes`, `framework` and
`API`, none of which the question contains -- the mechanism works. It just
does not pay here, for reasons the setup makes plain:

- **The queries are already long.** They are the full StackOverflow post, title
  plus 600 characters of body, a median of 166 tokens. HyDE's gains are
  reported on short queries with little to go on; there is no vocabulary gap
  left to fill.
- **The generator does not know this corpus.** These are 2008-2016 answers
  about niche platform APIs. A plausible invention points somewhere plausible
  and wrong.
- **The encoder already bridges most of the gap.** It was trained on
  question-passage pairs, which is why dense retrieval alone reaches 0.83
  without any help.

And the table says so directly: adding the generated text to the question
changes almost nothing, which means the generated text carried almost no signal
the question did not already have.

### doc2query: giving every answer the questions it answers

HyDE failed from the query side, so the same gap was attacked from the corpus
side. `6_doc2query.py` asks `gpt-4o-mini` to read each of the 3,000 answers and
write three questions it would answer, then prepends them to the document. The
generation is easier in this direction: the answer is in front of the model,
and it only has to say what the answer answers, rather than invent a solution
it does not know.

| Corpus                        | Retriever | Hit@1 | Hit@3 | Hit@5 | MRR   | Misses |
|-------------------------------|-----------|-------|-------|-------|-------|--------|
| answers only (baseline)       | v1 dense  | 0.63  | 0.78  | 0.83  | 0.707 | 17     |
| answers only (baseline)       | v2 hybrid | 0.69  | 0.83  | 0.85  | 0.756 | 15     |
| answers + generated questions | v1 dense  | 0.68  | 0.78  | 0.82  | 0.736 | 18     |
| answers + generated questions | v2 hybrid | 0.72  | 0.87  | 0.89  | 0.794 | 11     |

Hit@5 rises from 0.85 to 0.89 and four more queries are answered. Where the
gain comes from is the interesting part: dense retrieval alone does not improve
at all, slipping from 0.83 to 0.82. The entire effect lives in the hybrid.

That matches what the failure export said earlier -- BM25 was blind on 13 of
the 15 queries the hybrid missed, while the dense arm had found 7 of them. The
encoder was already bridging the question-answer gap as well as it could; BM25
had no question-shaped text to match against. Generated questions give it some,
and the arm that was carrying least starts carrying its share. The lesson
generalises past this corpus: an augmentation can be worth four points to a
pipeline and nothing to one of its components, so "does it help" is the wrong
granularity to measure at.

**How much of this is the benchmark rather than the method.** The test queries
are the real questions these answers belong to. A generated question that lands
near the real one makes this particular task easier without necessarily helping
a genuinely unseen query. Measuring the word overlap between each generated
question and the real one, against a random document as control:

| Generated questions for | Median overlap with the real question |
|-------------------------|---------------------------------------|
| the answer's own document | 0.136 |
| a random document         | 0.078 |

Overlap runs about 1.7x the control, on an absolute scale where any two
questions about the same topic share some words. That is not evidence the gain
is an artifact, and it is not evidence that it is not. What can be said is that
this number should be reported next to the 0.89, and that confirming the gain
would need queries the corpus has never seen -- which this dataset cannot
supply, since its questions are exactly what the answers were written for.

A second observation: a larger encoder reached 0.89 too, by an unrelated route.
Two different interventions stopping at the same figure suggests the remaining
eleven failures are not about vocabulary at all.

### Reading the eleven failures that survive

Two unrelated interventions -- a larger encoder, and doc2query -- both stop at
Hit@5 0.89. That coincidence is a reason to look at what is left rather than
reach for a third method. All eleven queries the augmented hybrid still misses
were read, with the answer key and the documents returned instead.

Most of them are not retrieval failures.

**Five have other documents that answer them just as well.** The clearest is
q_010, "Calling an external command in Python". Its answer key recommends
`subprocess.call`. The three documents retrieved ahead of it also recommend
`subprocess`, with working examples. The retriever did its job; the grader
counts a miss because the ids differ. A question that generic has many correct
answers in a 3,000-document corpus, and the benchmark recognises exactly one.

**Two have answer keys that contain no answer.** The key for q_096, "Numpy
array of dicts", reads in full: *"How to make a two dimensional i & j is
explained really well on the site already at this: [link]. Hope this helps,
cheers!"* It is a pointer to another question. q_090's key opens "The actual
answer - here" and then discusses `httplib2` certificate paths, while the
question is about packaging gspread into an exe. No retriever can find
information that the document does not contain.

**Three answer the question in vocabulary the question does not use.** q_062
asks why building the `bsdiff` module fails; the key says `apt-get install
python3-dev` and never mentions bsdiff. q_019 asks for a wxPython alternative
with stylesheet support and the key answers "PyQt with Qt style sheets", while
the corpus holds many documents that really are about wxPython and legitimately
rank above it.

**One query carries almost no signal.** q_046 is the bare error string "module
object has no attribute 'create_frame'".

So roughly seven of eleven are not fixable by retrieval. They are consequences
of two choices the benchmark had to make: that the highest-voted answer is the
only correct document, and that one document is correct per query. Neither
survives contact with a corpus where the same question is asked many times and
the top-voted answer is sometimes a link.

This is what the 0.89 ceiling is made of. It is not the point at which these
methods stop working; it is the point at which the ground truth stops being
able to tell a right answer from another right answer. Raising it means
changing how correctness is defined -- accepting any document that answers the
query, which needs judgements this dataset does not carry -- not changing the
retriever.

## Why this exists

When a developer hits an error, the official docs are often too terse and the
community answers are a mix of solutions, outdated workarounds and noise. A RAG
system over that content lives or dies on retrieval: if the right answer is not
among the handful of documents handed to the model, no amount of prompting
recovers it. Retrieval quality is the ceiling of the whole system, which makes
"which architecture actually retrieves best here" worth measuring rather than
assuming. Nothing in this repository generates text or trains anything: every
model is downloaded pre-trained and frozen, and the deliverable is a table.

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
The compute device is pinned too, to cpu, overridable with `DEVRAG_DEVICE`:
sentence-transformers otherwise selects MPS on this machine, which runs out of
memory on models larger than bge-small and makes measurements taken on
different devices incomparable.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python 1_data.py
.venv/bin/python 2_index.py
.venv/bin/python 3_retrievers.py > step3_results.txt
.venv/bin/python 4_eval.py
```

Scripts 1 to 4 need no account of any kind. Scripts 5 and 6 are the exception:
they call `gpt-4o-mini` and read `OPENAI_API_KEY` from the environment or from
a `.env` file, which `.gitignore` excludes. `5_hyde.py` makes one call per query
and `6_doc2query.py` one per document, about 3,100 in total, under a dollar at
current prices. Both cache their generations under `data/`, so a second run is
free, and both are numbered after the benchmark proper so that scripts 1 to 4
stay reproducible by anyone.

`1_data.py` writes `data/docs.json` (3,000 documents) and `data/questions.json`
(100 queries with answer keys), then prints one query and its ground-truth
document so the cleaning can be checked by eye. It takes about 12 minutes,
almost all of it scanning and cleaning raw rows.

`2_index.py` embeds the corpus into `chroma_db/` (about a minute on CPU), builds
the BM25 index, and runs a probe query so a mis-built index is visible
immediately. Later stages reopen that collection instead of rebuilding it.

`3_retrievers.py` scores all three retrievers over every query and prints the
comparison table; `step3_results.txt` in this repository is that output.

The pinned versions in `requirements.txt` are not cosmetic. Resolvers accept
looser combinations that then fail at import time, so the file records a set
verified to actually run.

## Status

- [x] `1_data.py` -- corpus and question set
- [x] `2_index.py` -- ChromaDB vector index and BM25 index
- [x] `3_retrievers.py` -- the three retrievers and their comparison
- [x] `4_eval.py` -- per-query failure dump, `bad_cases.json`
- [x] `5_hyde.py` -- hypothetical-answer retrieval (needs an OpenAI key)
- [x] `6_doc2query.py` -- corpus augmented with generated questions (same)

`main.py` was planned as a single entry point and dropped: `3_retrievers.py`
already prints the comparison and `4_eval.py` the failure breakdown, so a
wrapper would only re-run the 12-minute data build to produce output that
already exists. The six numbered scripts are the interface: 1 to 4 are the
benchmark and need no account, 5 and 6 are the two augmentation experiments and
need an OpenAI key.

Planned next: a relevance judgement that admits more than one correct document
per query, since that is what the surviving failures say is binding; then
combining the two changes that worked, since it is not known whether they
rescue the same four queries or different ones; then replacing the data source
with GitHub Discussions or live StackOverflow, and adding score-based and
time-decay reranking.

Chunking was considered and dropped: only 7.6% of documents exceed the
embedding model's 512-token window, and those keep a median 77% of their text,
so splitting them is worth a point or two at most. Measuring that before
building it is the reason it is not in the codebase.

## Known limitations

**Ground truth is the highest-voted answer, not the accepted one, and exactly
one document per query is correct.** This dataset carries no `is_accepted`
field, and the benchmark has no way to accept a second document that answers
the query equally well. Reading the surviving failures turned this from a
caveat into the binding constraint: of eleven, five are queries where the
documents retrieved ahead of the key answer the question too, and two have keys
that are links rather than answers. Any Hit Rate reported here is therefore a
lower bound on how often a useful document was returned, and the gap widens as
the corpus grows and repeats itself.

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

**The BM25 tokenizer is still lossy.** It now emits each identifier whole and
split, so a query naming `ATSFont` can match `ATSFontGetFileReference`, but it
lowercases and keeps only letters, digits and underscores, so `-1` and `1`
still collapse together and punctuation that carries meaning in code is
dropped. Splitting identifiers improved ranking and found nothing new, so what
is left of this limitation is unlikely to be worth much either.

**Latency figures are CPU figures**, measured on an Intel Mac with the device
pinned to cpu. An earlier version of this file claimed the machine had no MPS;
it does, and sentence-transformers was quietly using it, which is also what
made the first latency measurements incoherent. The pin costs speed -- building
the index takes 400 seconds on cpu against 60 on MPS -- and buys figures that
are comparable across runs and across models, which is what a benchmark needs.
These numbers are meaningful relative to each other, not as production
numbers.

**One corpus, one query set, one embedding model.** Every conclusion here is
conditional on that setup. The reranker finding covers two independently
trained models and both ways of combining them with the retriever, which rules
out the obvious confounds, but it remains a result about answer-only
StackOverflow Python content rather than about reranking in general.
