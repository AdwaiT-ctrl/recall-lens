"""A source-locked RAG path for the full local stack. Generation never changes ranking."""

import json
import re

from .encoders import INDEX, TextEncoder
from .ranking import Catalog, words
from .source import DATA, digest

REV = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
CHECKSUM = "495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749"


def verified_quote(answer, passage):
    # Only display the full original sentence. Do not silently omit qualifying language.
    answer = answer.strip(" \n\t\"'.")
    if (
        len(answer) < 4
        or not words(answer)
        or answer.lower() in {"unknown", "none", "not found", "not available"}
    ):
        return None
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage)
    pattern = re.compile(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", re.I)
    matches = [p for p in parts if pattern.search(p)]
    return matches[0] if len(matches) == 1 and len(matches[0]) < 650 else None


def ask(query, question):
    import numpy as np
    import torch
    from langchain_core.prompts import PromptTemplate
    from langchain_core.runnables import RunnableLambda
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(3)
    path = DATA / "flan"
    if not (path / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="google/flan-t5-small",
            revision=REV,
            local_dir=path,
            allow_patterns=["*.json", "model.safetensors"],
        )
    if digest((path / "model.safetensors").read_bytes()) != CHECKSUM:
        raise ValueError("FLAN weight mismatch")
    docs = json.loads((INDEX / "notices.json").read_text())
    enc = TextEncoder()
    catalog = Catalog(docs, np.fromfile(INDEX / "text.bin", dtype="<f4").reshape(-1, 384))
    hit = catalog.rank(query, enc([query])[0], json.loads((INDEX / "fusion.json").read_text()))[0]
    d = next(d for d in docs if d["id"] == hit["id"])
    result = {
        "query": query,
        "question": question,
        "source": d["url"],
        "id": d["id"],
        "quote": None,
    }
    if hit["missing_codes"] or not hit["matched"]:
        return result
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).eval()
    prompt = PromptTemplate.from_template(
        "Read the passage and copy the shortest answer from it. If unavailable, answer unknown.\nPassage: {passage}\nQuestion: {question}\nAnswer:"
    )

    def run(value):
        inputs = tokenizer(value.to_string(), return_tensors="pt", max_length=512, truncation=True)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=42, do_sample=False, num_beams=2)
        return tokenizer.decode(output[0], skip_special_tokens=True)

    chain = prompt | RunnableLambda(run) | RunnableLambda(lambda s: verified_quote(s, d["text"]))
    result["quote"] = chain.invoke({"passage": d["text"][:1450], "question": question})
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Retrieve a notice and select an exact sentence or abstain."
    )
    p.add_argument("product")
    p.add_argument("question")
    args = p.parse_args()
    print(json.dumps(ask(args.product, args.question), indent=2))
