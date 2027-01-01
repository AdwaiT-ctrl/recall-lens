"""Export CPU models, verify numeric drift and precompute index vectors."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from .source import DATA, digest, save

MODELS = Path("web/public/models")
INDEX = Path("web/public/index")
REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
MOBILE_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def session(path):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=cfg, providers=["CPUExecutionProvider"])


def preprocess(im):
    im = ImageOps.exif_transpose(im).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return (
        ((np.asarray(im) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
        .transpose(2, 0, 1)
        .astype("float32")
    )


class TextEncoder:
    def __init__(self):
        self.model = session(MODELS / "text.onnx")
        self.tok = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.tok.enable_truncation(max_length=96)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")

    def __call__(self, texts):
        pieces = []
        for i in range(0, len(texts), 32):
            batch = self.tok.encode_batch(texts[i : i + 32])
            pieces.append(
                self.model.run(
                    None,
                    {
                        "ids": np.array([t.ids for t in batch], dtype="int64"),
                        "mask": np.array([t.attention_mask for t in batch], dtype="int64"),
                    },
                )[0]
            )
        return np.vstack(pieces)


def export():
    import httpx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from torch.nn import functional as F
    from torchvision.models import mobilenet_v3_small
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    MODELS.mkdir(parents=True, exist_ok=True)
    key = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(key, revision=REVISION)
    tok.backend_tokenizer.save(str(MODELS / "tokenizer.json"))
    save(MODELS / "vocab.json", tok.get_vocab())

    class Sentence(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_pretrained(
                key, revision=REVISION, attn_implementation="eager", use_safetensors=True
            )

        def forward(self, ids, mask):
            h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
            weights = mask.unsqueeze(-1).float()
            return F.normalize((h * weights).sum(1) / weights.sum(1).clamp(min=1), dim=1)

    model = Sentence().eval()
    sample = ["Anker portable power bank A1263", "Pressure cooking appliance"]
    t = tok(sample, return_tensors="pt", padding=True)
    args = (t.input_ids, t.attention_mask)
    original = DATA / "text-fp32.onnx"
    axes = {k: {0: "batch", 1: "tokens"} for k in ("ids", "mask")}
    torch.onnx.export(
        model,
        args,
        str(original),
        input_names=["ids", "mask"],
        output_names=["embedding"],
        dynamic_axes=axes | {"embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        original,
        MODELS / "text.onnx",
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gather"],
    )
    with torch.inference_mode():
        baseline = model(*args).numpy()
    quant = TextEncoder()(sample)
    if (baseline * quant).sum(1).min() < 0.95:
        raise RuntimeError("Encoder drift")
    weight = DATA / "mobilenet.pth"
    if not weight.exists():
        r = httpx.get(
            "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth", timeout=120
        )
        r.raise_for_status()
        weight.write_bytes(r.content)
    if digest(weight.read_bytes()) != MOBILE_SHA:
        raise ValueError("Vision weight digest")
    vision = mobilenet_v3_small()
    vision.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"))
    vision.classifier = torch.nn.Identity()
    vision.eval()
    torch.onnx.export(
        vision,
        (torch.zeros(1, 3, 224, 224),),
        str(MODELS / "vision.onnx"),
        input_names=["pixels"],
        output_names=["feature"],
        dynamic_axes={"pixels": {0: "batch"}, "feature": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("Exported", [(p.name, p.stat().st_size) for p in MODELS.glob("*")], flush=True)


def norm(a):
    return a / np.maximum(1e-9, np.linalg.norm(a, axis=1, keepdims=True))


def image_index():
    import shutil

    photos = Path("web/public/photos")
    photos.mkdir(parents=True, exist_ok=True)
    model = session(MODELS / "vision.onnx")
    good = [x for x in json.loads((DATA / "images.json").read_text()) if "sha256" in x]
    listed = {x["name"][:-2]: x for x in good if x["name"].endswith("-0")}
    if len(listed) < 60:
        raise ValueError("Insufficient image coverage")
    records = [(key, d) for key, d in sorted(listed.items())]
    second = [
        (x["name"][:-2], x)
        for x in good
        if x["name"].endswith("-1")
        and x["name"][:-2] in listed
        and x["sha256"] not in {k["sha256"] for k in listed.values()}
    ]

    def encode(records, copy):
        vecs = []
        paths = {}
        for k, item in records:
            path = DATA / "images" / item["name"]
            if digest(path.read_bytes()) != item["sha256"]:
                raise ValueError("Photo changed")
            with Image.open(path) as im:
                vector = model.run(None, {"pixels": preprocess(im)[None]})[0]
                if copy:
                    filename = k + "." + im.format.lower()
                    shutil.copyfile(path, photos / filename)
                    paths[k] = filename
            vecs.append(vector)
        return norm(np.vstack(vecs)), paths

    gallery, names = encode(records, True)
    queries, _ = encode(second, False)
    ranking = np.argsort(-(queries @ gallery.T), axis=1)
    truth = np.array([list(names).index(k) for k, _ in second])
    ranks = (ranking == truth[:, None]).argmax(1) + 1
    data = {
        "gallery": len(records),
        "queries": len(truth),
        "top1": float((ranks == 1).mean()),
        "top5": float((ranks <= 5).mean()),
    }
    INDEX.mkdir(parents=True, exist_ok=True)
    save(INDEX / "gallery.json", list(names.items()))
    gallery.astype("<f4").tofile(INDEX / "vision.bin")
    save(DATA / "vision-metrics.json", data)
    print("Photo retrieval", data, flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["export", "images"])
    step = p.parse_args().step
    start = time.perf_counter()
    (export if step == "export" else image_index)()
    print(step, round(time.perf_counter() - start, 2), "s")
