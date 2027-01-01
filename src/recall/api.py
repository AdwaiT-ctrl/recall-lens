"""Versioned, CPU-only serving with a disposable Redis feature cache."""

import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field
from redis import Redis, RedisError

from .encoders import INDEX, MODELS, TextEncoder, preprocess, session
from .ranking import Catalog, top, words
from .source import digest
from .store import Review, db, insert, setup


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=150)


def read(name):
    return json.loads((INDEX / name).read_text())


class Engine:
    def __init__(self):
        manifest = json.loads(Path("docs/manifest.json").read_text())
        for name, expected in manifest.items():
            if digest((INDEX.parent / name).read_bytes()) != expected:
                raise RuntimeError(f"Hash mismatch: {name}")
        self.version = read("release.json")["release"]
        if digest(json.dumps(manifest, sort_keys=True).encode())[:16] != self.version:
            raise RuntimeError("Wrong release")
        self.docs = read("notices.json")
        self.by_id = {d["id"]: d for d in self.docs}
        self.catalog = Catalog(
            self.docs, np.fromfile(INDEX / "text.bin", dtype="<f4").reshape(-1, 384)
        )
        self.encoder = TextEncoder()
        # Use the same INT8 query embeddings as the static client. Different
        # CPU kernels can otherwise swap near-tied results on the featured queries.
        fixtures = json.loads(Path("docs/parity.json").read_text())
        self.examples = {row["q"]: np.asarray(row["vector"], dtype="<f4") for row in fixtures}
        if read("examples.json") != {r["q"]: r["vector"] for r in fixtures}:
            raise ValueError("Browser and API sample features are out of sync")
        self.fusion = read("fusion.json")
        self.vision = session(MODELS / "vision.onnx")
        self.gallery = read("gallery.json")
        self.matrix = np.fromfile(INDEX / "vision.bin", dtype="<f4").reshape(len(self.gallery), 576)
        self.cache = (
            Redis.from_url(
                os.environ["REDIS_URL"],
                socket_timeout=0.15,
                socket_connect_timeout=0.15,
                retry_on_timeout=False,
            )
            if "REDIS_URL" in os.environ
            else None
        )

    def search(self, q):
        if not words(q):
            raise HTTPException(422, "Include a product name or identifier")
        key = "lens:" + self.version + ":" + digest(q.encode())
        cached = None
        try:
            if self.cache:
                cached = self.cache.get(key)
        except RedisError:
            logging.warning("Cache unavailable, using local inference")
        if cached is not None and len(cached) == 384 * 4:
            vector = np.frombuffer(cached, dtype="<f4")
            if np.isfinite(vector).all():
                return vector, True
        vector = self.examples[q] if q in self.examples else self.encoder([q])[0]
        try:
            if self.cache:
                self.cache.set(key, vector.astype("<f4").tobytes(), ex=1800)
        except RedisError:
            logging.warning("Feature not cached")
        return vector, False


@asynccontextmanager
async def lifespan(app):
    if os.getenv("DATABASE_URL"):
        setup()
    app.state.engine = Engine()
    yield
    if app.state.engine.cache:
        app.state.engine.cache.close()


app = FastAPI(title="RecallLens", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    e = app.state.engine
    return {"release": e.version, "notices": len(e.docs), "photos": len(e.gallery)}


@app.post("/v1/search")
def search(body: SearchRequest):
    e = app.state.engine
    v, hit = e.search(body.query)
    rows = e.catalog.rank(body.query, v, e.fusion)
    return {
        "release": e.version,
        "cache_hit": hit,
        "candidates": [r | {"notice": e.by_id[r["id"]]} for r in rows],
    }


@app.post("/v1/photos")
def photo(file: UploadFile):
    payload = file.file.read(10_000_001)
    if len(payload) > 10_000_000:
        raise HTTPException(413, "Image exceeds 10 MB")
    try:
        with Image.open(io.BytesIO(payload)) as im:
            if im.format not in ("JPEG", "PNG", "WEBP") or im.width * im.height > 20_000_000:
                raise ValueError()
            pixels = preprocess(im)[None]
    except (UnidentifiedImageError, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Unsupported image or unsafe dimensions") from exc
    e = app.state.engine
    v = e.vision.run(None, {"pixels": pixels})[0][0]
    sims = e.matrix @ v / max(np.linalg.norm(v), 1e-9)
    return {
        "release": e.version,
        "candidates": [{"id": e.gallery[i][0], "cosine": float(sims[i])} for i in top(sims, 5)],
    }


@app.post("/v1/reviews")
def submit(review: Review):
    e = app.state.engine
    if not os.getenv("DATABASE_URL"):
        raise HTTPException(503, "Review storage requires PostgreSQL")
    if review.release != e.version:
        raise HTTPException(409, "Stale model release")
    if review.notice not in e.by_id:
        raise HTTPException(404, "Unknown notice")
    try:
        return {"created": insert(review), "request_id": str(review.request_id)}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/v1/reviews")
def report():
    if not os.getenv("DATABASE_URL"):
        raise HTTPException(503, "Review storage requires PostgreSQL")
    with db() as con:
        rows = con.execute(
            "select notice,decision,count(*) from review_facts where release=%s group by 1,2 order by 1,2",
            (app.state.engine.version,),
        ).fetchall()
    return [{"notice": n, "decision": d, "reviews": count} for n, d, count in rows]
