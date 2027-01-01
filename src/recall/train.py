"""Temporal retrieval benchmark. Fixed test split with separately generated queries."""

import json
import os
import platform
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .encoders import INDEX, MODELS, REVISION, TextEncoder, session
from .ranking import FEATURES, Catalog, top, words
from .source import DATA, digest, save


def batches(docs, captions):
    pairs = []
    for i, d in enumerate(docs):
        name = " ".join(words(d["name"]))
        text = " ".join(words(d["text"]))
        for alt in captions[d["id"]]:
            q = re.sub(
                r"\b(recalled|recall|photo|image|example of|close up of)\b", " ", alt, flags=re.I
            )
            q = " ".join(words(q))
            if 3 <= len(q.split()) <= 22 and q != name and q not in text and d["id"] not in q:
                pairs.append((i, q))
                break
    counts = Counter(q for i, q in pairs)
    return [(i, q) for i, q in pairs if counts[q] == 1]


def benchmark_encoder(encoder, qs):
    other = session(DATA / "text-fp32.onnx")
    out = []
    for q in qs[:64]:
        t = encoder.tok.encode(q)
        feed = {
            "ids": np.array([t.ids], dtype="int64"),
            "mask": np.array([t.attention_mask], dtype="int64"),
        }
        start = time.perf_counter_ns()
        y = other.run(None, feed)[0]
        middle = time.perf_counter_ns()
        z = encoder.model.run(None, feed)[0]
        end = time.perf_counter_ns()
        out.append([(middle - start) / 1e6, (end - middle) / 1e6, float((y * z).sum())])
    a = np.array(out)[4:]
    return {
        "queries": len(a),
        "fp32_bytes": (DATA / "text-fp32.onnx").stat().st_size,
        "int8_bytes": (MODELS / "text.onnx").stat().st_size,
        "fp32_p95_ms": np.percentile(a[:, 0], 95),
        "int8_p95_ms": np.percentile(a[:, 1], 95),
        "mean_cosine": a[:, 2].mean(),
        "machine": platform.machine(),
    }


def aggregate(ranks):
    r = np.array(ranks)
    return {
        "r1": float(np.mean(r == 1)),
        "r5": float(np.mean(r <= 5)),
        "mrr10": float(np.mean(np.where(r <= 10, 1 / r, 0))),
    }


def train():
    docs = json.loads((DATA / "notices.json").read_text())
    cap = json.loads((DATA / "captions.json").read_text())
    pairs = batches(docs, cap)
    encoder = TextEncoder()
    qs = [q for i, q in pairs]
    print(len(pairs), "unique caption queries", flush=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    vectors = encoder([d["name"] + ". " + d["text"] for d in docs])
    # Dynamic activation scales depend on the minibatch. Reproduce one browser request per query.
    qv = np.vstack([encoder([q]) for q in qs])
    vectors.astype("<f4").tofile(INDEX / "text.bin")
    np.save(DATA / "queries.npy", qv)
    save(INDEX / "notices.json", docs)
    report = {
        "encoder": benchmark_encoder(encoder, qs),
        "source": json.loads((DATA / "source.json").read_text()),
        "revision": REVISION,
    }
    years = np.array([int(d["date"][:4]) for d in docs])
    for split, lo, hi in [("train", 2022, 2024), ("validation", 2025, 2025), ("test", 2026, 2026)]:
        ids = np.where(years <= hi)[0]
        catalog = Catalog([docs[i] for i in ids], vectors[ids])
        rows = []
        xx = []
        yy = []
        for (answer, q), v in zip(pairs, qv, strict=True):
            if not lo <= years[answer] <= hi:
                continue
            ix, x, bm, sem = catalog.candidates(q, v)
            label = (ids[ix] == answer).astype(int)
            xx.append(x)
            yy.append(label)
            rows.append((answer, q, ix, x, top(bm, 10), top(sem, 10)))
        xx = np.vstack(xx)
        yy = np.concatenate(yy)
        if split == "train":
            model = LogisticRegression(max_iter=1000, random_state=42, C=1.0).fit(xx, yy)
            params = {
                "features": FEATURES,
                "weights": model.coef_[0].tolist(),
                "bias": float(model.intercept_[0]),
                "top": 20,
            }
            save(INDEX / "fusion.json", params)
        ranks = {"bm25": [], "dense": [], "hybrid": []}
        audit = []
        for answer, q, ix, x, bm, sem in rows:
            score = model.decision_function(x)
            ranking = ix[top(score, 10)]
            for name, order in zip(ranks, [bm, sem, ranking], strict=True):
                match = np.flatnonzero(ids[order] == answer)
                ranks[name].append(int(match[0] + 1) if match.size else 11)
            audit.append(
                {
                    "query": q,
                    "expected": docs[answer]["id"],
                    "predicted": docs[ids[ranking[0]]]["id"],
                    **{k: v[-1] if v[-1] <= 10 else None for k, v in ranks.items()},
                }
            )
        report[split] = {
            "queries": len(rows),
            "documents": len(ids),
            "pairs": len(yy),
            "candidate_recall": float(sum(yy) / len(rows)),
            "average_precision": float(average_precision_score(yy, model.decision_function(xx))),
            **{k: aggregate(v) for k, v in ranks.items()},
        }
        if split == "test":
            rng = np.random.default_rng(42)
            delta = (np.array(ranks["hybrid"]) == 1).astype(int) - (
                np.array(ranks["bm25"]) == 1
            ).astype(int)
            ci = np.percentile(rng.choice(delta, size=(4000, len(delta))).mean(axis=1), [2.5, 97.5])
            report[split]["delta_r1_ci95"] = ci.tolist()
            fp = session(DATA / "text-fp32.onnx")
            matches = 0
            for _answer, q, ix, x, _bm, _sem in rows:
                t = encoder.tok.encode(q)
                v = fp.run(
                    None,
                    {
                        "ids": np.array([t.ids], dtype="int64"),
                        "mask": np.array([t.attention_mask], dtype="int64"),
                    },
                )[0][0]
                predicted = catalog.rank(q, v, params)[0]["id"]
                matches += predicted == docs[ids[ix[model.decision_function(x).argmax()]]]["id"]
            report[split]["fp32_query_agreement"] = matches / len(rows)
            save("docs/queries.json", audit)
        print(split, report[split], flush=True)
    if report["test"]["queries"] < 100:
        raise ValueError("Test coverage insufficient")
    save(DATA / "text-metrics.json", report)
    parity = []
    for q in [
        "Anker power bank A1263",
        "Anker power bank A1366",
        "Anker power bank A1264",
        "Ninja Foodi OP300",
        "BlendJet 2 blender",
        "Fitbit Ionic",
        "rechargeable speakers",
        "espresso maker steam",
    ]:
        vector = encoder([q])[0]
        parity.append(
            dict(
                q=q, vector=vector.tolist(), ids=[r["id"] for r in catalog.rank(q, vector, params)]
            )
        )
    save("docs/parity.json", parity)
    print([(p["q"], p["ids"][:2]) for p in parity])


def release():
    report = json.loads((DATA / "text-metrics.json").read_text())
    report["vision"] = json.loads((DATA / "vision-metrics.json").read_text())
    files = sorted(
        [
            p
            for root in [INDEX, MODELS]
            for p in root.iterdir()
            if p.name not in {"release.json", "examples.json"} and p.is_file()
        ]
    )
    manifest = {str(p.relative_to("web/public")): digest(p.read_bytes()) for p in files}
    report["release"] = digest(json.dumps(manifest, sort_keys=True).encode())[:16]
    save(INDEX / "release.json", report)
    Path("docs/benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save("docs/manifest.json", manifest)
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    os.environ["MLFLOW_TELEMETRY_ENABLED"] = "false"
    import mlflow

    mlflow.set_tracking_uri((DATA / "mlruns").resolve().as_uri())
    mlflow.set_experiment("notice-retrieval")
    with mlflow.start_run(run_name=report["release"]):
        mlflow.log_params(
            {"revision": REVISION, "train_end": 2024, "test": 2026, "seed": 42, "candidate_k": 20}
        )
        mlflow.log_metrics(
            {
                f"{split}_{model}_{k}": v
                for split in ["validation", "test"]
                for model in ["bm25", "dense", "hybrid"]
                for k, v in report[split][model].items()
            }
        )
        for f in [
            "docs/benchmark.json",
            "docs/queries.json",
            "docs/manifest.json",
            str(INDEX / "fusion.json"),
        ]:
            mlflow.log_artifact(f)
    print("Tracked release", report["release"])


if __name__ == "__main__":
    import sys

    {"train": train, "release": release}[sys.argv[1]]()
