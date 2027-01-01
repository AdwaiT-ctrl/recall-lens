"""Verify the complete serving bundle and its provenance before use."""

import hashlib
import json
from pathlib import Path


def verify():
    root = Path("web/public")
    manifest = json.loads(Path("docs/manifest.json").read_bytes())
    for key, expected in manifest.items():
        if hashlib.sha256((root / key).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Corrupt asset: {key}")
    release = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    report = json.loads(Path("docs/benchmark.json").read_bytes())
    if report["release"] != release or report != json.loads(
        (root / "index/release.json").read_bytes()
    ):
        raise ValueError("Metrics do not match this release")
    print(release, len(manifest), "SHA-256 digests and metrics verified")


if __name__ == "__main__":
    verify()
