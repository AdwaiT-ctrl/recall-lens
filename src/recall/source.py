"""Bounded, replayable CPSC ingestion. Images stay local until a notice is served."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

DATA = Path("state")
FEED = "https://www.saferproducts.gov/RestWebServices/Recall?format=json&RecallDateStart=2022-01-01&RecallDateEnd=2026-11-30"
FAMILY = re.compile(
    r"power bank|charg|vacuum|blend|speaker|heater|ice maker|cooler|cooker|air fry|espresso|batter|power station|smartwatch|coffee|fan\b|mixer|toaster|humidifier|e-bike",
    re.I,
)
EXAMPLES = ["25338", "23147", "25247", "24069", "22089", "25253"]


def atomic(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)
    path.chmod(0o644)


def save(path, obj):
    atomic(
        Path(path),
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(),
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(url, photo=False):
    p = urlparse(url)
    if (
        p.scheme != "https"
        or p.netloc not in ("www.cpsc.gov", "cpsc.gov")
        or not p.path.startswith("/s3fs-public/" if photo else "/Recalls/")
    ):
        raise ValueError("Unexpected CPSC URL")
    return url


def fetch(url, limit=24_000_000):
    if url != FEED:
        check(url, True)
    for retry in range(3):
        try:
            with httpx.stream(
                "GET",
                url,
                timeout=40,
                headers={"User-Agent": "RecallLens/1.0 (public recall research)"},
            ) as r:
                r.raise_for_status()
                out = bytearray()
                for block in r.iter_bytes():
                    out.extend(block)
                    if len(out) > limit:
                        raise ValueError("Response exceeds size limit")
                return bytes(out)
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {
                400,
                403,
                404,
                410,
            }:
                raise
            if retry == 2:
                raise
            time.sleep(2**retry)
    raise RuntimeError("Fetch failed")


class Notice(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(pattern=r"^\d{5,6}$")
    date: date
    name: str = Field(min_length=2)
    text: str = Field(min_length=5)
    url: str
    photo: str

    @field_validator("url")
    @classmethod
    def valid_url(cls, v):
        return check(v)


def normalize(raw):
    records = []
    quarantine = []
    captions = {}
    seen = set()
    photos = {}
    repairs = []
    for x in raw:
        try:
            rid = x["RecallNumber"]
            url = x["URL"].strip()
            if url.startswith("hhttps://www.cpsc.gov/Recalls/"):
                url = url[1:]
                repairs.append(rid)
            if url.startswith("https:/www.cpsc.gov/Recalls/"):
                url = url.replace("https:/", "https://", 1)
                repairs.append(rid)
            urls = []
            for item in x["Images"]:
                try:
                    urls.append(check(item["URL"].strip(), True))
                except ValueError:
                    continue
            notice = Notice(
                id=rid,
                date=x["RecallDate"][:10],
                name=x["Products"][0]["Name"],
                text=x["Description"],
                url=url,
                photo=urls[0] if urls else "",
            )
            if rid in seen:
                raise ValueError("duplicate notice")
            if not date(2022, 1, 1) <= notice.date <= date(2026, 11, 30):
                raise ValueError("out of bounds")
            seen.add(rid)
            captions[rid] = [i.get("Caption") or "" for i in x["Images"]]
            if FAMILY.search(notice.name) and urls:
                photos[rid] = urls[:2]
            records.append(notice.model_dump(mode="json"))
        except (IndexError, KeyError, ValueError, TypeError, AttributeError) as exc:
            quarantine.append(
                {
                    "id": str(x.get("RecallNumber", "")) if isinstance(x, dict) else None,
                    "reason": str(exc)[:220],
                }
            )
    return sorted(records, key=lambda d: d["id"]), captions, photos, quarantine, repairs


def photo(pair):
    name, url = pair
    path = DATA / "images" / name
    try:
        if not path.exists():
            time.sleep(0.8)
            payload = fetch(url, 10_000_000)
            import io

            with Image.open(io.BytesIO(payload)) as im:
                if im.format not in ("PNG", "JPEG", "WEBP") or im.width * im.height > 18_000_000:
                    raise ValueError("format or dimensions")
                im.verify()
            atomic(path, payload)
        return {"name": name, "url": url, "sha256": digest(path.read_bytes())}
    except (httpx.HTTPError, ValueError, OSError, SyntaxError) as exc:
        return {"name": name, "url": url, "error": str(exc)[:150]}


def run(refresh=False, images=False):
    raw = DATA / "raw.json"
    body = fetch(FEED) if refresh or not raw.exists() else raw.read_bytes()
    rows = json.loads(body)
    if not isinstance(rows, list):
        raise ValueError("Expected feed array")
    docs, captions, photos, bad, repairs = normalize(rows)
    save(DATA / "quarantine.json", bad)
    if len(docs) < 1500 or len(bad) > 0.01 * len(rows):
        raise ValueError("Coverage guard failed")
    atomic(raw, body)
    save(DATA / "notices.json", docs)
    save(DATA / "captions.json", captions)
    info = {
        "source": FEED,
        "raw_sha256": digest(body),
        "rows": len(rows),
        "valid": len(docs),
        "repairs": repairs,
        "rejected": len(bad),
        "selected": len(photos),
    }
    save(DATA / "source.json", info)
    print(info, flush=True)
    if images:
        jobs = [(f"{k}-{i}", url) for k, v in photos.items() for i, url in enumerate(v)]
        with ThreadPoolExecutor(3) as pool:
            status = list(pool.map(photo, jobs))
        save(DATA / "images.json", status)
        print(len(status), "photo requests", sum("error" in r for r in status), "excluded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--images", action="store_true")
    run(**vars(p.parse_args()))
