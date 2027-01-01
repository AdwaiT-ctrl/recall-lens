import json
from pathlib import Path

import numpy as np

from recall.triage import evaluate


def test_every_budget_matches_audited_predictions():
    rows = sorted(json.loads(Path("docs/queue.json").read_bytes()), key=lambda r: r["index"])
    truth = json.loads(Path("docs/queries.json").read_bytes())
    chart = json.loads(Path("web/app/budget.json").read_bytes())
    report = json.loads(Path("docs/triage.json").read_bytes())
    release = json.loads(Path("docs/benchmark.json").read_bytes())["release"]
    assert chart["release"] == report["release"] == release
    for i, (row, query) in enumerate(zip(rows, truth, strict=True)):
        assert i == row["index"] and row["query"] == query["query"]
        assert row["predicted"] == query["predicted"]
        assert row["error"] == (query["expected"] != query["predicted"])
    labels = np.array([int(r["error"]) for r in rows])
    assert labels.sum() == report["errors"]
    for name, field, method in [
        ("model", "mean", "dropout_mean"),
        ("spread", "sd", "dropout_deviation"),
        ("margin", "margin", "small_margin"),
    ]:
        priority = np.array([r[field] for r in rows]) * (-1 if field == "margin" else 1)
        assert labels[np.argsort(-priority, kind="stable")].cumsum().tolist() == chart[name]
        metrics = evaluate(labels, priority, report["budget"])
        for k, v in metrics.items():
            assert np.isclose(v, report[method][k])
