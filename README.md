# Outage Detective

[![CI](https://github.com/anagvenkat/Outage-Detective/actions/workflows/ci.yml/badge.svg)](https://github.com/anagvenkat/Outage-Detective/actions/workflows/ci.yml)

Describe the symptoms of an outage. Get back real incidents that looked the same, what turned out
to have caused them, and what to check first.

![The page after a search for a reconnect storm](docs/screenshot.png)

It is a retrieval-augmented generation (RAG) system over 239 public postmortems from companies
such as Cloudflare, GitHub, AWS and Slack. Search combines BM25 and vector embeddings, an
optional second stage re-ranks the result, and Claude can explain it with citations. Everything except the
explanation runs on a CPU without an API key.

## What I learned from measuring it

- **Search finds incidents with the right cause almost twice as often as chance.** With the original incident
  hidden, 30% of the top five share its root cause, against 17% for random incidents. The true cause is
  among the top three suggestions for 65% of queries, against 54% for always naming the three commonest causes.
- **Similar symptoms often have different causes.** The first suggestion is right only 28% of the time. So the
  page shows a spread of causes with a check for each, and not one confident answer.
- **Re-ranking looked good and then didn't hold up.** On the 59 development queries both re-rankers found the incident more often.
  On the 110 held-out queries neither beat plain hybrid search, and they cost 88 and 794 ms instead of 5. Both are
  included, and both are off by default.
- **Hybrid search was worth it.** It matches BM25 at finding an incident and beats it at finding the cause.

## Quick start

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run outage index      # downloads the postmortems and a 90 MB model, then builds the index
uv run outage search "Writes to Postgres fail since this morning, reads work, disk is fine"
uv run outage serve      # web page on http://localhost:8000, API docs on /docs
```

For explanations with Claude, install the extra with `uv sync --extra llm` and set
`ANTHROPIC_API_KEY` before you start the server. Or use Docker:

```sh
docker build -t outage-detective .
docker run -p 8000:8000 -v outage-cache:/app/.cache -e ANTHROPIC_API_KEY outage-detective
```

## How it works

```mermaid
flowchart LR
  S[Symptoms] --> B[BM25]
  S --> E[Embedding search]
  B --> F[Rank fusion]
  E --> F
  F -.->|top 30| R[Optional re-ranker]
  F --> V[Vote on causes]
  R -.-> V
  V --> C[Claude, with citations]
```

| Step | What it does | Code |
|---|---|---|
| Ingest | Downloads a pinned commit of the postmortems, adds cause labels, packs whole sentences into passages | `corpus/`, `chunking.py` |
| Index | SQLite file. Vectors are keyed by a hash of the text, so a rebuild embeds only what changed | `index/store.py` |
| First stage | BM25 written from scratch, exact vector search, reciprocal rank fusion | `index/bm25.py`, `retrieval.py` |
| Re-rank | Optional: late interaction or a cross-encoder. Set `OUTAGE_RERANKER` | `rerank.py` |
| Diagnose | The ten closest incidents vote for their causes | `diagnose.py` |
| Explain | Streams an answer whose citations point into the reports | `answer.py` |

Some decisions and their reasons:

- **No vector database.** There are 748 passages, and comparing a query with all of them takes
  less than a millisecond. A separate service would add work and no speed. `Searcher` is the place
  to change that for a corpus of millions.
- **ONNX Runtime instead of PyTorch.** The same models run without a multi-gigabyte install.
  Downloads are pinned to a commit or a checksum.
- **The explanation is optional.** Search, causes and checks work without a language model, so the
  tool still helps when a provider is the thing that is down.
- **Any corpus works.** Only `corpus/` and `taxonomy.py` know about outages. The benchmark below
  runs the same code on scientific abstracts.

## Evaluation

### Test design

Every incident has a label for its root cause, one of 13 classes such as "configuration change" or
"hard limit reached". For 169 of them there is also a query that describes only what an on-call
engineer would see. Two questions follow:

1. **Find the incident.** Does the query bring back the incident that it was written from?
2. **Same cause.** With that incident hidden, do other incidents with the same root cause come back?
   This is the useful question in a real outage, and the hard one.

Things that would make the scores look better than they are, and what stops them:

- **The answer leaks into the query.** `outage check-data` runs in CI. It fails if a query names its
  own cause, shares six words in a row with its source, or names the company.
- **Two reports of one event.** They share a group. They are hidden together and are always in the
  same split.
- **Tuning on the test set.** A third of the events (59 queries) were used for every choice. The other 110 queries
  were run once, after the choices were fixed.
- **Reading noise as progress.** Each score has a 95% bootstrap interval, and systems are compared query by
  query.

### Results on the 110 held-out queries

| System | Find the incident: hit@1 | MRR@10 | Same cause: precision@5 | True cause in top 3 | Median ms |
|---|---|---|---|---|---|
| No search | | | 0.166 | 0.536 | |
| BM25 | 0.800 | 0.865 | 0.236 | 0.518 | <1 |
| Embeddings (MiniLM) | 0.636 | 0.732 | 0.296 | 0.518 | 5 |
| **Hybrid (default)** | **0.818** | **0.873** | **0.304** | **0.655** | **5** |
| Hybrid + late interaction | 0.827 | 0.884 | 0.296 | 0.555 | 88 |
| Hybrid + cross-encoder | 0.827 | 0.874 | 0.264 | 0.573 | 794 |

"No search" is the share of all incidents with that cause, and a guess of the three commonest causes. Times are for 4 CPU cores.

What the paired intervals support:

- Hybrid against no search: precision@5 +0.137 (0.10 to 0.18), and top 3 +0.118 (0.02 to 0.22).
- Hybrid against BM25: precision@5 +0.067 (0.03 to 0.10). For finding the incident there is no clear difference.
- Late interaction against hybrid: top 3 -0.100 (-0.17 to -0.03). It is worse, although it was better on the
  development queries (+0.051).
- Cross-encoder against hybrid: precision@5 -0.040 (-0.07 to -0.01). My guess at the reason: it was trained to find passages that
  answer a web search question, and a report with the same cause doesn't have to answer the symptoms.
- BGE-small instead of MiniLM: no clear gain anywhere.

I had picked late interaction as the default from the development queries and turned it off after this run, so the
choice of the default did use the test set.

The complete tables, with every system and the paired differences, are in [`results/`](results).

### Does the search code itself work?

[SciFact](https://github.com/allenai/scifact) is a public benchmark with published scores, so it
shows whether an odd result comes from the data or from a bug. nDCG@10 on 300 claims and 5,183
abstracts:

| System | This repo | Published |
|---|---|---|
| BM25 | 0.670 | 0.665 ([BEIR paper](https://arxiv.org/abs/2104.08663)) |
| Dense, MiniLM | 0.679 | 0.645 ([MTEB results](https://github.com/embeddings-benchmark/results)) |
| Dense, BGE-small | 0.718 | 0.713 ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)) |
| Hybrid, MiniLM | 0.710 | |
| Hybrid, MiniLM, cross-encoder | 0.701 | |

BM25 and BGE-small land within 0.005 of the published scores. MiniLM scores higher here, probably
because long abstracts are split into passages instead of being cut off at the model's input limit.
Hybrid search beats BM25 and dense MiniLM on this set too, and the cross-encoder again adds no
measurable gain: the difference is -0.009, with a 95% interval of -0.04 to +0.02. The full table is
in [`results/scifact.md`](results/scifact.md).

### Run it yourself

```sh
uv run outage eval --split dev          # every system, about 4 minutes on 4 cores
uv run outage eval --split test
uv run outage eval --benchmark --rerankers cross-encoder
uv run outage gate                      # the quick check that CI runs on each push
```

## Limits

- **Labels and queries were drafted with a language model** from the postmortem summaries, and no second person
  has checked them. Outages often have several causes, so some labels are debatable.
- **The reports are summaries.** They come from [icco/postmortems](https://github.com/icco/postmortems),
  where many were written by a language model from the original post. Follow the link before you rely on a detail.
- **The set is small.** With 110 queries, differences of a few points can't be told apart from chance.
- **Explanations are not evaluated yet.** The code around the Claude call is tested with a fake client only. Citations show where a claim comes from. They don't prove that the
  conclusion is right.
- **Public postmortems are a biased sample.** Large companies write most of them, about their most interesting failures.

## Development

```sh
uv run pytest        # needs no network, models are replaced by fakes
uv run mypy
uv run ruff check
```

## Credits

Incident data: [icco/postmortems](https://github.com/icco/postmortems) (GPL-3.0), which builds on
[danluu/post-mortems](https://github.com/danluu/post-mortems). It is downloaded at build time and
not part of this repository. Models: all-MiniLM-L6-v2, bge-small-en-v1.5 and ms-marco-MiniLM-L-6-v2.
This project's code is under the MIT licence.
