"""Evaluate independently labelled field photos. See README for CSV format."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from leaf import load, predict, resize

bundle = load()
root = Path("artifacts")
classes = bundle[1]["labels"]
rows = []
with open("field.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        label = row["label"]
        if label not in classes:
            raise ValueError(f"Unknown label {label}. See artifacts/classes.txt")
        with Image.open(row["path"]) as im:
            x = resize(im)
        res = predict(bundle, x)
        raw = predict((bundle[0], dict(bundle[1], cutoff=0.0, radius=float("inf"))), x)
        actual = raw["crop"] + "___" + raw["disease"]
        rows.append(
            [
                row["path"],
                label,
                actual,
                res["confidence"],
                res["unsure"],
                label == actual,
            ]
        )
if not rows:
    raise ValueError("Add images to field.csv first")
with open("field-results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "label", "top_guess", "confidence", "unsure", "correct"])
    w.writerows(rows)
score = np.mean([r[-1] for r in rows])
ref = json.loads((root / "CNN.json").read_text())["accuracy"]
print(
    f"N={len(rows)}, raw field accuracy {score:.2%}, dataset {ref:.2%}, drop {(ref - score) * 100:.1f} percentage points"
)
print("Accepted", sum(not r[-2] for r in rows), "out of", len(rows))
