# Code walkthrough

[Search a listing](https://adwait-ctrl.github.io/recall-lens/) · [Replay reviews](https://adwait-ctrl.github.io/recall-lens/#report) · [Watch the demo](https://adwait-ctrl.github.io/recall-lens/demo.mp4)

## A 30-second demo

1. **Find evidence.** Start with A1263 and open the source description. The reviewer can see exactly which identifier matched.
2. **Show a failure.** Change the last digit to A1264. Similar products still rank highly, but the notice lacks that code. Click A1366 to see a different notice.
3. **Try a photo.** The sample is an alternate view of a pressure cooker. The image model runs on the device. Check the product label before reaching a conclusion.
4. **Make a decision.** Open Model report. Set the budget to 50. The learned queue catches 26 of 33 ranking errors, versus 19 for the smallest score gaps. At 100 reviews it catches 32. These are replay results on caption queries.

## Where each technology earns its place

| Engineering question | Implementation | Evidence |
| --- | --- | --- |
| How is raw data trusted? | Python, HTTPX, Pydantic, retries, bounds, allowlisted URLs and quarantine | [Source](../src/recall/source.py) |
| Where do text and image vectors come from? | PyTorch, torchvision, Hugging Face Transformers, MiniLM and MobileNetV3 with CPU ONNX export | [Encoders](../src/recall/encoders.py) |
| Why hybrid retrieval? | BM25 preserves rare terms. Exact vector search finds related wording. scikit-learn learns six feature weights. | [Retrieval](../src/recall/ranking.py) and [training](../src/recall/train.py) |
| How does uncertainty change the workflow? | A PyTorch network ranks likely retrieval mistakes with Monte Carlo dropout. Compare PR-AUC, average precision and recall at a fixed review budget. | [Classifier](../src/recall/triage.py) and [audit](queue.json) |
| Where is generative AI useful? | LangChain routes a local FLAN-T5 answer through a unique-sentence check with abstention. | [Retrieval-augmented QA](../src/recall/evidence.py) |
| How does a visitor use it for free? | React, Next.js, TypeScript, WebAssembly and ONNX Runtime Web handle custom searches. JavaScript and Playwright exercise the static export. | [Inference](../web/app/inference.ts), [ranking](../web/app/rank.ts) and [browser test](../web/tests/browser.mjs) |
| How do repeated requests stay cheap? | FastAPI serves versioned REST routes. Redis caches 384-dimensional features for 30 minutes and can fail independently. | [Serving](../src/recall/api.py) |
| What happens after a crash? | SQL transactions and a PostgreSQL outbox couple the review to its event. Kafka redelivery converges on one review fact. | [Storage](../src/recall/store.py), [relay](../src/recall/events.py) and [replay](../scripts/replay.py) |
| Can another engineer audit the numbers? | Apache Airflow runs release checks and local PySpark SQL joins. Parquet partitions expose monthly and identifier slices. | [DAG](../dags/catalog.py) and [warehouse](../scripts/warehouse.py) |
| What exactly was shipped? | MLflow tracks experiments. SHA-256 pins nine artifacts. boto3 writes a verified snapshot to S3-compatible MinIO. Docker Compose and GitHub Actions reproduce the release. | [Manifest](manifest.json), [archive](../src/recall/archive.py), [Compose](../compose.yaml), [CI](../.github/workflows/ci.yml) |

## Design questions worth discussing

**Why keep BM25?** It wins three queries that hybrid ranking loses. The five-query net improvement has a confidence interval crossing zero. Compare both, then collect independently labeled seller descriptions before making a rollout decision.

**Why use a full vector scan?** The text matrix is under 3 MB. A browser can download it once. At much larger scale, profile memory, index build time, tail latency and approximate recall before introducing a vector service.

**What does “exactly once” mean here?** The transport can deliver duplicates. A uniqueness constraint makes the PostgreSQL projection idempotent for a given review ID. A new UUID represents a distinct review.

**Where does the evaluation stop?** The released search corpus is static. Same-source captions differ from seller language. The local stack demonstrates stream processing and S3 interoperability. It provides no evidence for hosted AWS services, managed vector search, GPU acceleration or multi-node throughput.
