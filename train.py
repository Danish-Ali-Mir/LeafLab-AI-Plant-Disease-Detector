import argparse
import copy
import csv
import hashlib
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from leaf import CNN, resize, tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
out = Path("artifacts")


def data(path, limit):
    images, labels, seen, names = [], [], set(), []
    with zipfile.ZipFile(path) as z:
        files = [
            p
            for p in sorted(z.namelist())
            if p.startswith("PlantVillage/")
            and p.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        np.random.default_rng(42).shuffle(files)
        for p in files:
            folder = Path(p).parent.name
            crop, _, disease = folder.replace("Pepper__bell", "Bell pepper").partition(
                "_"
            )
            if crop not in ["Bell pepper", "Potato", "Tomato"]:
                continue
            label = crop + "___" + " ".join(disease.split("_")).strip()
            if limit and labels.count(label) >= limit:
                continue
            raw = z.read(p)
            key = hashlib.sha256(raw).digest()
            if key in seen:
                continue
            seen.add(key)
            with Image.open(io.BytesIO(raw)) as im:
                images.append(resize(im))
            labels.append(label)
            names.append(p)
    classes, y = np.unique(labels, return_inverse=True)
    print(len(images), classes, flush=True)
    assert len(classes) == 15, "Expected the emmarex/plantdisease archive"
    a, tmp = train_test_split(
        np.arange(len(y)), test_size=0.30, stratify=y, random_state=42
    )
    b, c = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=42)
    with (out / "split.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "split"])
        for part, idx in zip(["train", "validation", "test"], [a, b, c]):
            w.writerows((names[i], labels[i], part) for i in idx)
    return np.stack(images), y, classes.tolist(), a, b, c


@torch.no_grad()
def evaluate(net, x, idx):
    net.eval()
    z = torch.cat(
        [
            net.encoder(tensor(x[j]).to(device))
            for j in np.array_split(idx, (len(idx) + 127) // 128)
        ]
    )
    return net.head(z).softmax(1).cpu(), z.cpu()


def fit(x, y, a, b, epochs, mode="Adam", augment=True):
    torch.manual_seed(42)
    net = CNN(int(y.max() + 1)).to(device)
    opt = (
        torch.optim.Adam(net.parameters(), lr=0.001)
        if mode == "Adam"
        else torch.optim.SGD(
            net.parameters(),
            lr=0.005 if mode == "Stochastic" else 0.03,
            momentum=0.9 if mode == "Momentum" else 0,
        )
    )
    size = {"Batch": len(a), "Stochastic": 1}.get(mode, 64)
    rng = np.random.default_rng(42)
    best = -1
    rows = []
    start = time.monotonic()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(a)
        loss_sum = correct = 0
        for i in range(0, len(a), size):
            ids = order[i : i + size]
            inputs = tensor(x[ids]).to(device)
            if augment:
                inputs = torch.rot90(inputs, int(rng.integers(4)), (2, 3))
                if rng.random() < 0.5:
                    inputs = inputs.flip(3)
                inputs = (
                    inputs + torch.rand(len(ids), 1, 1, 1, device=device) * 0.24 - 0.12
                ).clamp(-1, 1)
            targets = torch.from_numpy(y[ids]).long().to(device)
            opt.zero_grad()
            logits = net(inputs)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(ids)
            correct += (logits.argmax(1) == targets).sum().item()
        p, _ = evaluate(net, x, b)
        acc = (p.numpy().argmax(1) == y[b]).mean()
        val_loss = -np.log(p.numpy()[np.arange(len(b)), y[b]].clip(1e-10)).mean()
        rows.append(
            [
                mode,
                epoch + 1,
                loss_sum / len(a),
                correct / len(a),
                val_loss,
                acc,
                time.monotonic() - start,
            ]
        )
        print(mode, epoch + 1, "validation", round(acc, 4), flush=True)
        if acc > best:
            best = acc
            weights = copy.deepcopy(net.state_dict())
            if augment:
                torch.save(weights, out / "best.pt")
    net.load_state_dict(weights)
    return net, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    out.mkdir(exist_ok=True)
    print(device, args, flush=True)
    x, y, labels, a, b, c = data(args.archive, args.limit)
    net, rows = fit(x, y, a, b, args.epochs)
    from experiments import report

    report(x, y, labels, a, b, c, net, rows, args, fit, evaluate, out)
