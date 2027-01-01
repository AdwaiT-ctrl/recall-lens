"""Can a reviewer find first-result mistakes on a budget? A held-out queue replay."""

import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from .encoders import INDEX
from .ranking import Catalog, top
from .source import DATA, save
from .train import batches


def evaluate(labels, priority, budget):
    if not np.isfinite(priority).all() or labels.shape != priority.shape:
        raise ValueError("Expected one finite priority per query")
    order = top(priority, budget)
    precision, recall, _ = precision_recall_curve(labels, priority)
    found = int(labels[order].sum())
    return {
        "caught": found,
        "precision": found / len(order),
        "recall": found / int(labels.sum()),
        "average_precision": float(average_precision_score(labels, priority)),
        "pr_auc": float(auc(recall, precision)),
    }


def features(docs, pairs, embeddings, weights, year):
    # Only features observable before opening the ground truth. Rebuild each
    # year's actual search space, excluding subsequent years' notices.
    indices = [i for i, d in enumerate(docs) if int(d["date"][:4]) <= year]
    catalog = Catalog([docs[i] for i in indices], embeddings[indices])
    x, y, rows = [], [], []
    for (expected, q), v in pairs:
        if int(docs[expected]["date"][:4]) != year:
            continue
        ids, signals, bm, sem = catalog.candidates(q, v)
        scores = signals @ weights
        order = top(scores, 2)
        winner = order[0]
        doc = ids[winner]
        x.append(
            [
                float(scores[winner] - scores[order[1]]),
                float(scores[winner]),
                *signals[winner].tolist(),
                float(bm.argmax() == sem.argmax()),
            ]
        )
        y.append(int(indices[doc] != expected))
        rows.append((q, catalog.docs[doc]["id"]))
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64), rows


def run():
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(1)
    docs = json.loads((INDEX / "notices.json").read_bytes())
    pairs = batches(docs, json.loads((DATA / "captions.json").read_bytes()))
    samples = list(zip(pairs, np.load(DATA / "queries.npy"), strict=True))
    vectors = np.fromfile(INDEX / "text.bin", dtype="<f4").reshape(-1, 384)
    weights = np.array(json.loads((INDEX / "fusion.json").read_bytes())["weights"])
    x, y, _ = features(docs, samples, vectors, weights, 2025)
    if y.sum() < 10 or not np.isfinite(x).all():
        raise ValueError("Insufficient training errors or invalid features")
    scale = StandardScaler().fit(x)
    tx = torch.from_numpy(scale.transform(x))
    ty = torch.from_numpy(y).float()
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Dropout(0.25), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((1 - y).sum() / y.sum())))
    for _ in range(100):
        opt.zero_grad()
        logits = net(tx).squeeze(1)
        loss = loss_fn(logits, ty)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid training loss")
        loss.backward()
        opt.step()
    test, errors, rows = features(docs, samples, vectors, weights, 2026)
    audit = json.loads(Path("docs/queries.json").read_bytes())
    if rows != [(r["query"], r["predicted"]) for r in audit] or not np.array_equal(
        errors, [a["hybrid"] != 1 for a in audit]
    ):
        raise ValueError("Triage must use the audited test predictions")
    # Keep dropout active during inference. The mean is a ranking signal,
    # not an estimate of product risk or a calibrated probability.
    with torch.inference_mode():
        query = torch.from_numpy(scale.transform(test))
        draws = torch.stack([net(query).squeeze(1).sigmoid() for _ in range(64)]).numpy()
    if (
        draws.shape != (64, len(rows))
        or not np.isfinite(draws).all()
        or not draws.std(axis=0).any()
    ):
        raise ValueError("Invalid dropout draws")
    mean = draws.mean(0)
    std = draws.std(0)
    budget = 50
    report = {
        "release": json.loads((INDEX / "release.json").read_bytes())["release"],
        "fit": len(y),
        "fit_errors": int(y.sum()),
        "test": len(errors),
        "errors": int(errors.sum()),
        "budget": budget,
        "random_expected": budget * float(errors.mean()),
        "small_margin": evaluate(errors, -test[:, 0], budget),
        "dropout_mean": evaluate(errors, mean, budget),
        "dropout_deviation": evaluate(errors, std, budget),
    }
    Path("docs/triage.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save(
        "docs/queue.json",
        [
            {
                "index": int(i),
                "query": rows[i][0],
                "predicted": rows[i][1],
                "mean": float(mean[i]),
                "sd": float(std[i]),
                "margin": float(test[i, 0]),
                "error": bool(errors[i]),
            }
            for i in top(mean, len(rows))
        ],
    )
    save(
        "web/app/budget.json",
        {
            "release": report["release"],
            "model": errors[top(mean, len(errors))].cumsum().tolist(),
            "margin": errors[top(-test[:, 0], len(errors))].cumsum().tolist(),
            "spread": errors[top(std, len(errors))].cumsum().tolist(),
        },
    )
    print(report)
    os.environ.update(MLFLOW_ALLOW_FILE_STORE="true", MLFLOW_TELEMETRY_ENABLED="false")
    import mlflow

    mlflow.set_tracking_uri((DATA / "mlruns").resolve().as_uri())
    mlflow.set_experiment("review-allocation")
    with mlflow.start_run(run_name=report["release"]):
        mlflow.log_params(
            {"seed": 42, "draws": 64, "train_year": 2025, "dropout": 0.25, "budget": budget}
        )
        for name in ["small_margin", "dropout_mean", "dropout_deviation"]:
            mlflow.log_metrics({f"{name}_{k}": v for k, v in report[name].items()})
        mlflow.log_artifact("docs/triage.json")
        mlflow.log_artifact("docs/queue.json")


if __name__ == "__main__":
    run()
