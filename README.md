# RecallLens

**[Try the live search](https://adwait-ctrl.github.io/recall-lens/) · [Watch the 30-second walkthrough](https://adwait-ctrl.github.io/recall-lens/demo.mp4) · [Change the review budget](https://adwait-ctrl.github.io/recall-lens/#report)**

[![CI](https://github.com/AdwaiT-ctrl/recall-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/AdwaiT-ctrl/recall-lens/actions/workflows/ci.yml)

**A secondhand listing says “Anker power bank.” Which recall should a marketplace reviewer open?** Similar product names can point to different notices. RecallLens ranks five candidates, highlights model numbers in the original text and flags missing identifiers. A reviewer can compare a photo locally and export the evidence.

Start with **A1263**, change one digit to **A1264**, then try **Sample photo**. No login or API key required. The browser downloads the models and runs the search on your device.

[![Reviewing an Anker power bank with an exact model number and highlighted source evidence](docs/review.png)](https://adwait-ctrl.github.io/recall-lens/)

> This research demo uses a frozen set of 1,878 U.S. Consumer Product Safety Commission notices from January 2022 through November 2026. A similar item, a missing result or a model number alone cannot establish safety or eligibility. [Check the current CPSC database](https://www.cpsc.gov/Recalls) and read the full notice.

## The harder problem is deciding what to review

On 496 held-out caption searches, the first result was wrong **33 times**. If a reviewer has time to inspect 50 searches, which 50 should they see?

| Priority rule | Errors found in 50 | Share of all 33 errors | PR-AUC |
| --- | ---: | ---: | ---: |
| Mean error score across 64 dropout passes | **26** | **78.8%** | **0.528** |
| Smallest gap between first and second place | 19 | 57.6% | 0.433 |
| Highest variation across dropout passes | 5 | 15.2% | 0.093 |
| Random order, expected | 3.33 | 10.1% | — |

The network learned from 373 searches in 2025, including only 23 errors. This is an exploratory, offline replay. It uses the same frozen rankings for every policy. The network ranks possible retrieval errors. Its scores are uncalibrated and say nothing about product risk.

[Move the slider](https://adwait-ctrl.github.io/recall-lens/#report) · [Inspect each prediction](docs/queue.json) · [Review the experiment](src/recall/triage.py) · [See how all 496 budgets are verified](tests/test_triage.py)

## Search quality

The evaluation asks whether a caption retrieves its original notice. The index contains product names and descriptions. Captions supply queries only. The reranker trained on 785 queries from 2022–24, used 2025 for validation and faced the full 1,878-notice catalog in the 2026 test.

| Method | First result | Top five | MRR@10 |
| --- | ---: | ---: | ---: |
| BM25 | 92.34% | 97.98% | 0.950 |
| MiniLM | 87.90% | 94.56% | 0.908 |
| Hybrid + logistic reranker | **93.35%** | **98.39%** | **0.955** |

- **Text.** The hybrid model ranked the source first in 463 cases and in the top five in 488. It gained eight first-place hits over BM25 and lost three. The paired 95% bootstrap interval for the difference spans −0.20 to +2.42 percentage points. There is no conclusive win over BM25 on this sample.
- **Photos.** MobileNetV3 retrieved the correct notice in the first five for 83 of 134 alternate views against 158 reference images. Photo similarity is a starting point for checking the product label.
- **Size.** INT8 reduced the text model from 90.37 MB to 22.85 MB. FP32 and INT8 query encoders agreed on the top result for all 496 queries against the same quantized index on the reference machine.

[Benchmark JSON](docs/benchmark.json) · [Per-query ranks and misses](docs/queries.json) · [Evaluation protocol and failure analysis](docs/engineering.md)

## Architecture

```mermaid
flowchart LR
  A[CPSC REST API] --> B[Bronze • raw JSON and images]
  B --> C[Silver • validated notices and quarantine]
  C --> D[Gold • text and image vectors]
  D --> E[BM25 + MiniLM + logistic reranker]
  D --> F[MobileNetV3 photo search]
  E --> G[Versioned release]
  F --> G
  E --> H[Temporal evaluation and review replay]
  H --> I[MLflow]
  H --> J[Airflow audit and Spark SQL marts]
  G --> J
  G --> K[Next.js and ONNX Runtime Web]
  G --> L[FastAPI and Redis]
  G --> M[MinIO archive]
  L --> N[PostgreSQL review and outbox]
  N --> O[Kafka]
  O --> P[Idempotent SQL projection]
```

**Two deployment paths share one model release.** GitHub Pages runs TypeScript ranking and ONNX inference in a browser. Presets reuse embeddings, then run the full ranking algorithm. Custom text and photos trigger local inference. The offline review replay uses recorded predictions. Export downloads JSON to the device.

The local service adds a versioned REST API, a Redis embedding cache, PostgreSQL transactions and Kafka event delivery. The public site has no connection to those databases. The optional local question-answering command uses LangChain and FLAN-T5 to select an exact source sentence or abstain.

## Quickstart

With Git, Bash, Make, Python 3 and Docker Compose v2 installed, run the following in a terminal.

```sh
git clone --single-branch https://github.com/AdwaiT-ctrl/recall-lens.git
cd recall-lens
make up
```

Open the [local review desk](http://127.0.0.1:8096/recall-lens/) or [interactive FastAPI docs](http://127.0.0.1:8095/docs). The first run downloads the pinned static release and container images. All ports bind to loopback. Use `make down` to stop the project and retain the named volumes.

```sh
curl -fsS http://127.0.0.1:8095/health
curl -fsS http://127.0.0.1:8095/v1/search -H 'Content-Type: application/json' -d '{"query":"Anker 535 A1366"}'
```

The sample query ranks CPSC notice **23-147** first. Every response includes the release identifier. Send a review UUID, notice, release and decision to `POST /v1/reviews`. The same UUID and body are safe to retry. Reusing the UUID with a different decision returns HTTP 409.

## Reproduce and inspect

Install [uv](https://docs.astral.sh/uv/), Node.js 24 and Chrome for development. Use a separate checkout for retraining because the data provider can revise records.

| Command | Purpose |
| --- | --- |
| `make setup` | Restore the release by immutable Git commit and install locked Python and npm dependencies |
| `make test` | Check hashes, lint, test Python, type-check TypeScript and verify ranking parity |
| `make browser` | Build a static export and exercise search, upload, export, ranking modes, mobile layout and review budget in Chrome |
| `make integration` | Start Compose, write a test review, replay it through Kafka and check the report after the commit offset advances |
| `make archive` | Build local MinIO, upload nine artifacts, then read and hash them before committing the manifest |
| `make audit` | Run the Airflow DAG locally with Spark SQL and Java 21, after setup |
| `make train` | Ingest source data, export models, fit the ranker, replay prioritization and log experiments to MLflow |
| `make tour` | Recreate the captioned walkthrough with Chrome and FFmpeg after setup |

Read the [engineering guide](docs/engineering.md) for the training contract, monitoring, failure modes and the local evidence command. The [code walkthrough](docs/interview.md) connects each technology to a concrete design choice.

## Sources and credits

Notices and photographs come from the [CPSC recall API](https://www.cpsc.gov/Recalls/CPSC-Recalls-Application-Program-Interface-API-Information). [CPSC reuse guidance](https://www.cpsc.gov/About-CPSC/Policies-Statements-and-Directives/Privacy-Policy) applies. This independent project has no CPSC affiliation or endorsement.

The project uses [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html), and optionally [FLAN-T5 Small](https://huggingface.co/google/flan-t5-small). See [third-party notices](web/public/credits.txt) and [licenses](web/public/licenses/). Interface review used [unslop](https://github.com/heydamir/unslop).
