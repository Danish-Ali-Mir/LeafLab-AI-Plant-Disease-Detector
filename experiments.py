import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from leaf import FEATURES, features, gate


def linear(x, target, lr):
    design = np.c_[np.ones(len(x)), x]
    w = np.zeros(design.shape[1])
    losses = []
    for _ in range(250):
        err = design @ w - target
        losses.append(np.mean(err**2))
        w -= lr * design.T @ err / len(x)
    return w, losses


def classifier(x, y, test, hidden=0):
    # Softmax regression or one hidden layer with explicit backpropagation.
    rng = np.random.default_rng(42)
    t = np.eye(y.max() + 1)[y]
    if hidden:
        u = rng.normal(0, 0.3, (x.shape[1], hidden))
        bias = np.zeros(hidden)
    w = rng.normal(0, 0.1, (hidden or x.shape[1], t.shape[1]))
    b = np.zeros(t.shape[1])
    for _ in range(70):
        for ids in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 128))):
            h = np.tanh(x[ids] @ u + bias) if hidden else x[ids]
            score = h @ w + b
            p = np.exp(score - score.max(1, keepdims=True))
            delta = (p / p.sum(1, keepdims=True) - t[ids]) / len(ids)
            if hidden:
                dh = (delta @ w.T) * (1 - h * h)
                u -= 0.08 * x[ids].T @ dh
                bias -= 0.08 * dh.sum(0)
            w -= 0.08 * h.T @ delta
            b -= 0.08 * delta.sum(0)
    h = np.tanh(test @ u + bias) if hidden else test
    return (h @ w + b).argmax(1)


def report(x, y, labels, a, b, c, net, rows, args, fit, evaluate, out):
    def table(name, head, lines):
        with (out / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(lines)

    def save(name):
        plt.tight_layout()
        plt.savefig(out / (name + ".png"), dpi=130, bbox_inches="tight")
        plt.close()

    def curves(name, groups, axis="Loss"):
        for label, v in groups.items():
            plt.plot(np.arange(1, len(v) + 1), v, label=label)
        plt.xlabel("Epoch or iteration")
        plt.ylabel(axis)
        plt.legend()
        save(name)

    f = np.stack([features(i) for i in x])
    scaler = StandardScaler().fit(f[a])
    X = scaler.transform(f)
    t = f[:, -1]
    errors = []
    curves_data = {}
    for n in [1, len(FEATURES) - 1]:
        for lr in [0.005, 0.05]:
            w, loss = linear(X[a, :n], t[a], lr)
            curves_data[f"{n} inputs, lr {lr}"] = loss
            err = (np.c_[np.ones(len(c)), X[c, :n]] @ w).clip(0, 1) - t[c]
            errors.append([n, lr, np.abs(err).mean(), np.sqrt((err**2).mean())])
    table("severity", ["inputs", "lr", "MAE", "RMSE"], errors)
    curves("regression", curves_data, "Mean squared error")

    _, za = evaluate(net, x, a)
    pb, zb = evaluate(net, x, b)
    pc, zc = evaluate(net, x, c)
    km = KMeans(len(labels), random_state=42, n_init=3).fit(za.numpy())
    centers = torch.from_numpy(km.cluster_centers_)
    radius = torch.cdist(zb, centers).amin(1).quantile(0.95).item()
    good = pb.argmax(1).numpy() == y[b]
    cutoff = 0.95
    for threshold in np.arange(0.55, 0.96, 0.05):
        accept = gate(pb, zb, centers, float(threshold), radius).numpy()
        if accept.sum() >= 0.1 * len(b) and good[accept].mean() >= 0.9:
            cutoff = float(threshold)
            break
    torch.save(
        dict(
            labels=labels,
            weights=net.state_dict(),
            centers=centers,
            radius=radius,
            cutoff=cutoff,
            reg=torch.tensor(w),
            mean=torch.tensor(scaler.mean_[:-1]),
            scale=torch.tensor(scaler.scale_[:-1]),
        ),
        out / "model.pt",
    )
    pred = pc.argmax(1).numpy()
    keep = gate(pc, zc, centers, cutoff, radius).numpy()
    wrong = pred != y[c]
    stats = dict(
        train=len(a),
        validation=len(b),
        test=len(c),
        cutoff=cutoff,
        radius=radius,
        errors_before=int(wrong.sum()),
        accepted=int(keep.sum()),
        errors_accepted=int(wrong[keep].sum()),
        **vars(args),
    )
    (out / "run.json").write_text(json.dumps(stats, indent=2))
    (out / "classes.txt").write_text("\n".join(labels))
    coords = PCA(2).fit_transform(za.numpy())
    plt.figure(figsize=(10, 6))
    for j, l in enumerate(labels):
        plt.scatter(*coords[y[a] == j].T, s=5, label=l, color=plt.get_cmap("tab20")(j))
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    plt.title("Training embeddings by true label · PCA")
    save("clusters")
    tree = DecisionTreeClassifier(max_depth=12, random_state=42).fit(X[a], y[a])
    table(
        "importance",
        ["feature", "importance"],
        zip(FEATURES, tree.feature_importances_),
    )
    binary = np.array([int(not labels[i].endswith("healthy")) for i in y])
    models = {
        "CNN": pred,
        "Tree": tree.predict(X[c]),
        "Softmax": classifier(X[a], y[a], X[c]),
        "Sklearn": LogisticRegression(max_iter=500).fit(X[a], y[a]).predict(X[c]),
        "MLP": classifier(X[a], y[a], X[c], 64),
        "Binary": classifier(X[a], binary[a], X[c]),
    }
    summary = []
    for name, guess in models.items():
        target, names = (
            (binary[c], ["healthy", "affected"]) if name == "Binary" else (y[c], labels)
        )
        metrics = classification_report(
            target, guess, target_names=names, zero_division=0, output_dict=True
        )
        (out / (name + ".json")).write_text(json.dumps(metrics, indent=2))
        table(
            name + "_confusion",
            ["true / predicted"] + names,
            ([l, *r] for l, r in zip(names, confusion_matrix(target, guess))),
        )
        m = metrics["macro avg"]
        summary.append(
            [
                name,
                len(names),
                metrics["accuracy"],
                m["precision"],
                m["recall"],
                m["f1-score"],
            ]
        )
    table(
        "comparison",
        ["model", "classes", "accuracy", "macro_precision", "macro_recall", "macro_F1"],
        summary,
    )
    print(summary, flush=True)
    head = [
        "optimizer",
        "epoch",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
        "elapsed_s",
    ]
    table("training", head, rows)
    for index, metric in [(2, "Loss"), (3, "Accuracy")]:
        curves(
            metric,
            {
                "train": [r[index] for r in rows],
                "validation": [r[index + 2] for r in rows],
            },
            metric,
        )
    if args.trials:
        subset = np.random.default_rng(42).permutation(a)[:256]
        runs = []
        groups = {}
        for method in ["Batch", "Stochastic", "Mini-batch", "Momentum", "Adam"]:
            _, history = fit(x, y, subset, b, args.trials, method, False)
            runs.extend(history)
            groups[method] = [r[2] for r in history]
        table("optimizers", head, runs)
        curves("optimizers", groups)
