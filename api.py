import io
import json
from functools import lru_cache

import requests
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from leaf import load, predict, resize

app = FastAPI(title="LeafLab")
model = lru_cache(maxsize=1)(load)
keys = ["description", "care", "prevention", "consult"]
schema = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in keys},
    "required": keys,
    "additionalProperties": False,
}


def advise(result):
    prompt = """Give short, cautious gardening advice in English for this tentative image assessment.
    Use one sentence per field. Include when to consult an expert. Only suggest nonchemical care.
    No product names, chemical doses or definitive diagnoses. For healthy leaves recommend monitoring.
    Discoloration is an approximate color measure, not disease severity. Input: """
    try:
        r = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": "qwen2.5:3b",
                "stream": False,
                "format": schema,
                "options": {"temperature": 0.15, "num_predict": 400},
                "messages": [{"role": "user", "content": prompt + json.dumps(result)}],
            },
            timeout=(3, 90),
        )
        r.raise_for_status()
        obj = json.loads(r.json()["message"]["content"])
        if all(isinstance(obj[k], str) and obj[k].strip() for k in keys):
            return "Qwen2.5 3B", {k: obj[k] for k in keys}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass
    return "General guidance · Qwen unavailable", dict(
        description="This is a preliminary visual assessment.",
        care="Check both sides of nearby leaves and monitor changes.",
        prevention="Clean tools between plants.",
        consult="Ask a local agricultural expert to confirm symptoms before treatment.",
    )


@app.get("/health")
def health():
    try:
        model()
    except FileNotFoundError:
        return {"ready": False}
    return {"ready": True, "classes": len(model()[1]["labels"])}


@app.post("/predict")
def classify(file: UploadFile, advice: bool = True):
    raw = file.file.read(8_000_001)
    if len(raw) > 8_000_000:
        raise HTTPException(413, "Maximum size is 8 MB.")
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 24000000:
                raise ValueError()
            x = resize(im)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        raise HTTPException(400, "Use a valid JPG, PNG or WebP up to 24 megapixels.")
    try:
        result = predict(model(), x)
    except FileNotFoundError:
        raise HTTPException(503, "Install artifacts/model.pt and restart.")
    if advice and not result["unsure"]:
        result["source"], result["advice"] = advise(result)
    return result
