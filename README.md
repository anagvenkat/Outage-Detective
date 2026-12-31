# Outage Detective

[![CI](https://github.com/anagvenkat/Outage-Detective/actions/workflows/ci.yml/badge.svg)](https://github.com/anagvenkat/Outage-Detective/actions/workflows/ci.yml)

Search 239 public postmortems by symptom. Paste what you're seeing, get the incidents that looked
similar, what caused them, and what to check first.

**Try it: [outage-detective.vercel.app](https://outage-detective.vercel.app/)**

![Search results for a reconnect storm](docs/screenshot.png)

BM25 and embeddings, merged with reciprocal rank fusion. Two re-rankers are included but off,
because they didn't help (numbers below). With an API key, Claude writes a short explanation that
cites the reports. Everything else runs locally on a CPU.

## Running it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run outage index    # downloads the postmortems and a 90 MB model
uv run outage search "Writes to Postgres fail since this morning, reads work, disk is fine"
uv run outage serve    # http://localhost:8000
```

`search --json` prints JSON. For explanations, run `uv sync --extra llm` and set
`ANTHROPIC_API_KEY`. With Docker:

```sh
docker build -t outage-detective .
docker run -p 8000:8000 -v outage-cache:/app/.cache -e ANTHROPIC_API_KEY outage-detective
```

Settings are environment variables, see [`config.py`](src/outage_detective/config.py). For example,
`OUTAGE_RERANKER=cross-encoder` turns on the cross-encoder.

## Does it work?

Each incident is labelled with a root cause (13 classes, like "configuration change"). 169 of them
also have a query that describes only the symptoms. 59 queries were for tuning, and the table is
the other 110.

| | Finds the incident first | Same cause, top 5 | Right cause in top 3 | Median ms |
|---|---|---|---|---|
| No search | | 0.166 | 0.536 | |
| BM25 | 0.800 | 0.236 | 0.518 | <1 |
| Embeddings (MiniLM) | 0.636 | 0.296 | 0.518 | 5 |
| **Hybrid** | 0.818 | **0.304** | **0.655** | 5 |
| Hybrid + MaxSim | **0.827** | 0.296 | 0.555 | 88 |
| Hybrid + cross-encoder | **0.827** | 0.264 | 0.573 | 794 |

The first column asks for the incident the query came from. The next two hide that incident and look
at what else comes back, which is closer to a real outage. "No search" is random incidents, and
always guessing the three most common causes. Times are on 4 cores.

- Hybrid beats BM25 on cause (+0.067 in the top 5, 95% interval 0.03 to 0.10). On finding the
  incident they're about even.
- MaxSim looked better than hybrid on the tuning queries (+0.05 for the top 3), then came out worse
  on the test queries (-0.10, interval -0.17 to -0.03). It was the default until then, so the
  current default was picked with the test set.
- The top cause is right only 28% of the time. Different faults look alike from outside, so the page
  lists several causes and not one answer.

BGE-small did about as well as MiniLM. All numbers are in [`results/`](results).

### Where it fails

`outage misses` lists the queries where another incident came first, 9 of the 59 tuning queries. Two
of them:

> Our customers got an email in our name saying that we are shutting down. A database table was
> locked for a while by a copy job that no one on the team started.

This was a break-in at BrowserStack. Search put a slow CircleCI workflow incident first, probably
because of the locked table, and BrowserStack came 6th.

> The web app can't scale out, feature flag updates arrive late or not at all, and event ingestion
> is dropping data. The cloud status page is red for our main region.

LaunchDarkly during an AWS outage. It came 7th, behind a Google Cloud networking incident.

### Checking the search code

On [SciFact](https://github.com/allenai/scifact), nDCG@10 is close to published scores:

| | Here | Published |
|---|---|---|
| BM25 | 0.670 | 0.665 ([BEIR](https://arxiv.org/abs/2104.08663)) |
| MiniLM | 0.679 | 0.645 ([MTEB](https://github.com/embeddings-benchmark/results)) |
| BGE-small | 0.718 | 0.713 ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)) |

MiniLM is probably higher because long abstracts are split here and not cut off.

## Notes

- There's no vector database. It's 748 passages, and a NumPy dot product takes under a millisecond.
- Vectors are stored by a hash of their text, so rebuilding the index only embeds what changed.
- Reports of the same event are always in the same split and get hidden together.
- `outage check-data` fails if a query names its own cause or company, or copies six words in a row
  from the report. CI runs it, along with `outage gate`, which fails if search quality drops.

## Limits

- The labels and queries were drafted with a language model and haven't been checked by hand. Many
  outages have more than one cause, so some labels are debatable.
- The reports are summaries from [icco/postmortems](https://github.com/icco/postmortems), and many
  of those are machine-written too. Read the linked original before relying on one.
- 110 queries is a small test. Differences of a few points are noise.
- The Claude explanations have only been tested against a fake client, and their quality hasn't been
  measured.

## Development

```sh
uv run pytest    # no network needed
uv run mypy
uv run ruff check
uv run outage eval --split dev
```

## Credits

Postmortems from [icco/postmortems](https://github.com/icco/postmortems) (GPL-3.0, downloaded, not
included here), which builds on [danluu/post-mortems](https://github.com/danluu/post-mortems).
Models: all-MiniLM-L6-v2, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2. The code is MIT.
