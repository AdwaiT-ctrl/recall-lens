"""Black-box assertions against the local, isolated Compose stack."""

import json
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx


def run(c):
    snapshot = c.get("/health").raise_for_status().json()
    assert snapshot["notices"] > 1000
    body = {"query": "Anker A1263 power bank"}
    first = c.post("/v1/search", json=body).raise_for_status().json()
    again = c.post("/v1/search", json=body).raise_for_status().json()
    assert again["cache_hit"] and again["candidates"] == first["candidates"]
    assert first["candidates"][0]["id"] == "25338"
    assert c.post("/v1/search", json={"query": "   "}).status_code == 422
    photo = Path("web/public/photos/sample-25247.png").read_bytes()
    match = c.post("/v1/photos", files={"file": photo}).raise_for_status().json()
    assert match["candidates"][0]["id"] == "25247"
    assert c.post("/v1/photos", files={"file": b"not an image"}).status_code == 422
    print("Search, cache, photo & validation passed", flush=True)
    review = dict(
        request_id=str(uuid4()), release=snapshot["release"], notice="25338", decision="investigate"
    )

    def count():
        return sum(
            r["reviews"]
            for r in c.get("/v1/reviews").raise_for_status().json()
            if r["notice"] == review["notice"] and r["decision"] == review["decision"]
        )

    before = count()
    assert c.post("/v1/reviews", json=review | dict(release="0" * 16)).status_code == 409
    assert c.post("/v1/reviews", json=review).raise_for_status().json()["created"]
    assert not c.post("/v1/reviews", json=review).raise_for_status().json()["created"]
    assert (
        c.post("/v1/reviews", json=review | dict(decision="different_product")).status_code == 409
    )
    for _ in range(60):
        if count() > before:
            break
        time.sleep(1)
    assert count() == before + 1, "Check broker, relay and projection"
    subprocess.run(
        ["docker", "compose", "exec", "-T", "api", "python", "-", json.dumps(review)],
        input=Path("scripts/replay.py").read_bytes(),
        check=True,
        timeout=60,
    )
    assert count() == before + 1, "Duplicate delivery inflated the aggregate"
    print("PostgreSQL outbox, replay and Kafka projection passed")


if __name__ == "__main__":
    with httpx.Client(base_url="http://127.0.0.1:8095", timeout=15, trust_env=False) as client:
        run(client)
