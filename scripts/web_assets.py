"""Build browser assets without baking in any result IDs."""

import json
import shutil
from pathlib import Path

public = Path("web/public")
out = public / "ort"
out.mkdir(parents=True, exist_ok=True)
for ext in ("mjs", "wasm"):
    name = "ort-wasm-simd-threaded." + ext
    shutil.copyfile(Path("web/node_modules/onnxruntime-web/dist") / name, out / name)
samples = json.loads(Path("docs/parity.json").read_text())
(public / "index/examples.json").write_text(json.dumps({s["q"]: s["vector"] for s in samples}))
shutil.copyfile("state/images/25247-1", public / "photos/sample-25247.png")
