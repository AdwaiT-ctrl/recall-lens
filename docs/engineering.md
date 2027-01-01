# Engineering guide

[Run a search](https://adwait-ctrl.github.io/recall-lens/) · [Benchmark](benchmark.json) · [Code walkthrough](interview.md)

## What the benchmark can establish

The task is **known-item retrieval**. Given a product description in the form of a held-out photo caption, retrieve its parent notice. Every evaluated query has an answer in the catalog. These metrics cannot establish recall coverage for arbitrary listings or false-positive rates for products with no notice. Verifying actual recall applicability requires the official notice and the item's identifiers.

### Data contracts

| Layer | Materialization | Release checks |
| --- | --- | --- |
| Bronze | `state/raw.json` and `state/images/` | Bounded HTTP requests with retries, allowlisted hosts, image decoding and SHA-256 provenance |
| Silver | `state/notices.json`, `captions.json`, `quarantine.json` | Typed dates, five- or six-digit IDs, required names and descriptions, unique notices and date bounds |
| Gold | `web/public/index`, `web/public/models`, `state/warehouse/<release>` | Typed arrays, document counts, committed hashes, reference integrity and aggregate reconciliation |

The [fetcher](../src/recall/source.py) uses the [bounded CPSC endpoint](https://www.saferproducts.gov/RestWebServices/Recall?format=json&RecallDateStart=2022-01-01&RecallDateEnd=2026-11-30). The frozen response yielded 1,878 valid records. Two malformed HTTPS prefixes were repaired on records 26479 and 23137. The ingest refuses fewer than 1,500 valid records or more than 1% rejected. Individual photo failures are recorded separately so an image outage cannot remove a text notice. The source includes only the first product name from each notice alongside the full description.

### Ranking protocol

1. Select the first eligible caption per notice after normalizing words and stripping generic recall terms. Require 3–22 words. Exclude product-name equality, verbatim description substrings, captions containing the recall number and repeated normalized queries. The global uniqueness filter affects which examples qualify. Source wording, brand names and product families can still overlap.
2. Use documents through the end of each split. The fit catalog contains 921 notices, validation 1,341, and test 1,878. This is a year-based retrieval benchmark. A January query can see a December notice from its own year. A real-time simulation would need publication-time snapshots.
3. Generate the top 20 BM25 and top 20 cosine candidates. BM25 uses `k1=1.2` and `b=0.75`. A full scan of the 1,878 × 384 float32 index needs about 2.88 MB of vector data. Exact search avoids approximation and a network dependency. Benchmark a larger corpus before choosing an approximate index.
4. Fit scikit-learn logistic regression on 25,956 candidate pairs from 785 training queries. The six features are log-transformed BM25, cosine, unique term coverage in the document and name, identifier coverage and a missing-identifier flag. Model codes use an alphanumeric token heuristic. Numeric-only codes, punctuation and spelling variations can defeat it.
5. Compute success at ranks one and five plus mean reciprocal rank truncated at ten over **all** queries. The candidate pool captured 492 of 496 correct notices. Four losses occurred before reranking. A null rank in [the audit](queries.json) means outside the first ten. Paired bootstrap resampling uses 4,000 query samples with replacement and seed 42. The interval assumes independent queries and does not account for product-family clustering.

A useful failure case is the caption about Besslly tea lights and preinstalled button cells. BM25 ranks the correct notice 26396 first. Hybrid search puts it sixth behind other similar descriptions. The learned review queue flags that query first. This is one reason to expose both methods and let reviewers inspect the source.

### Review allocation

Freeze the retriever, then train a **separate** error classifier with the 2025 validation predictions. Its nine inputs are the winner's six features, winning logit without its constant bias, gap to the runner-up and agreement between BM25 and MiniLM. Standardization uses 2025 data only. A 16-unit ReLU hidden layer with 25% dropout feeds a binary output. Training uses class-weighted BCE, AdamW, 100 full-batch updates and seed 42.

The 2026 replay checks the predicted ID of every row against the ranking audit. At inference, 64 stochastic passes produce a mean and standard deviation. Ranking by the mean caught 26 errors in 50 inspections. Ranking by dispersion caught just five. A high dropout variance is a weak standalone signal here. Seven errors still fell outside the learned queue. There were only 23 positive training examples and 33 test errors. The experiment was developed after inspecting retrieval results and needs a fresh sample before use in a marketplace.

[Metrics](triage.json) distinguish trapezoidal PR-AUC and average precision. Only the ordering matters. At budget B, random inspection finds B × 33 / 496 errors in expectation. [The test](../tests/test_triage.py) reconstructs every plotted value from query-level evidence. No live review records enter training.

### Image and inference contracts

The visual subset samples appliance and electronics families by name. Of 305 photo requests from 164 notices, 294 succeeded. The first available reference in position zero for each eligible notice produced 158 gallery entries. A second image from the same notice was eligible if it differed byte-for-byte from every gallery item. That yielded 134 alternate views. Near duplicates and images of labels are possible. Top-one and top-five retrieval were 68/134 and 83/134.

The [encoder export](../src/recall/encoders.py) removes the MobileNet classifier and produces 576 features per image. Image inputs are RGB, resized to 224 × 224 and normalized by channel. Browser and PIL resizing can differ. A gallery image can retrieve itself when using **Find similar**. The **Sample photo** uses a separate view.

MiniLM uses masked mean pooling, L2 normalization and a 96-token limit. INT8 dynamic quantization covers MatMul and Gather. Warm CPU p95 for the reference arm64 run was 1.42 ms for FP32 and 1.09 ms for INT8, excluding tokenization, network, ranking and browser startup. The measurement used 60 single-query runs after four warmups, FP32 first. Hardware, thermal state and execution providers matter. Top-result agreement compared the two **query** encoders against a fixed INT8-generated index.

A Linux CI run exposed two near-tied candidates swapping fourth and fifth positions across CPU architectures. Featured queries reuse identical vectors in the browser and API. Python and TypeScript then score the release independently. Native ONNX inference is tested separately for shape, finiteness, cosine drift and the first result on eight probes.

## Local operations

`make setup` installs runtime and test dependencies with uv and npm. The Git commit in [Makefile](../Makefile) pins the Pages bundle. `make up` serves the prebuilt copy of that release and starts the backend. `make web` builds the current UI into `web/out`. `make browser` tests the export through a temporary loopback server.

### Rebuild from public data

In a separate working copy, run `make train` with Python 3.12, uv and Node 24. It downloads public model weights and photos. Linux training dependencies can be much larger than the CPU serving image. For a source refresh after the first run use `PYTHONPATH=src .venv/bin/python -m recall.source --refresh --images` before training. Existing image files are cached by notice and position, so use a fresh working copy for a full resnapshot.

Raw snapshots, training checkpoints and MLflow runs stay in `state/`. Inspect both local experiments with the following command after training.

```sh
MLFLOW_ALLOW_FILE_STORE=true .venv/bin/python - <<'PY'
from pathlib import Path
from mlflow import MlflowClient
client = MlflowClient(tracking_uri=Path("state/mlruns").resolve().as_uri())
for name in ["notice-retrieval", "review-allocation"]:
    experiment = client.get_experiment_by_name(name)
    for run in client.search_runs([experiment.experiment_id]):
        print(name, run.info.status, run.data.metrics)
PY
```

The known SHA-256 hashes describe this publication. Re-fetching a mutable API, model export differences and hardware may change the output. `make up` guards against installing an older release over a changed training report. Inspect a new build with `make test` and `make browser`. Publish a separately reviewed static export and pin its immutable Git SHA with the matching report.

### Local question answering

```sh
uv sync --locked --group training
PYTHONPATH=src .venv/bin/python -m recall.evidence 'Anker power bank A1263' 'Where is the model number printed?'
```

The first run downloads the pinned FLAN-T5 Small weights. For this example, the returned quote is `The model number "A1263" and serial number "SN" are printed on the bottom.` Missing identifiers or a nonunique generated answer return a null quote. [The code](../src/recall/evidence.py) only emits an original sentence. This guarantees string provenance. It cannot guarantee that the selected sentence answers the question. No generated text changes the ranking or evaluates product safety.

### Scheduling and recovery

- Set `JAVA_HOME` to a full Java 21 runtime with `jdk.incubator.vector`. `make audit` installs Airflow and PySpark separately, migrates a local metadata database and executes the [weekly DAG](../dags/catalog.py) once. The command does not leave a scheduler running. The job verifies the installed release, reconciles the held-out results, writes partitioned Parquet and runs regression tests. It does not update the public catalog.
- If hashing fails, compare [the manifest](manifest.json) with the installed snapshot before restarting. The API refuses mismatches. Redis failures fall back to the encoder. Cache keys include the release and query digest and expire after 30 minutes.
- A PostgreSQL transaction inserts a review and its outbox row. The relay locks unsent rows, awaits Kafka acknowledgment and marks them sent. A crash after acknowledgment can duplicate delivery. The consumer writes by request UUID before committing the Kafka offset. `make integration` sends a duplicate and waits for the committed offset before checking the aggregate.
- For a stalled report inspect `docker compose logs relay broker` and `docker compose exec pg psql -U review -d review -c "select count(*) from outbox where sent_at is null"`. After restoring the broker, restart the relay and check `GET /v1/reviews`. Invalid events stop consumption for investigation.
- `make archive` uses the S3 protocol against local MinIO. The container builds from a pinned upstream Go source release. Objects are stored by content hash, verified on read and referenced by a release manifest. This is a model archive. Back up the database separately to retain review history.

The stack is a local reference deployment with development credentials, a single broker and no external identity gateway. Keep the API on loopback. A shared service needs access control, request quotas, retention rules, operational alerts and redundant infrastructure. No cloud account or GPU is required.
