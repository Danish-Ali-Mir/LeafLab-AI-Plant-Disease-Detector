import numpy as np
import torch
from PIL import ImageOps
from scipy import ndimage
from torch import nn

FEATURES = [
    "red",
    "green",
    "blue",
    "red_sd",
    "green_sd",
    "blue_sd",
    "spots",
    "texture",
    "discolored",
]


def resize(im):
    return np.array(ImageOps.exif_transpose(im).convert("RGB").resize((128, 128)))


def features(rgb):
    x = rgb.astype("float32") / 255
    r, g, b = x.transpose(2, 0, 1)
    mask = (x.max(2) - x.min(2) > 0.085) & (g + b + r > 0.24)
    pixels = x[mask] if mask.any() else x.reshape(-1, 3)
    damage = mask & (r > 0.92 * g) & (r > 1.22 * b)
    ids, _ = ndimage.label(damage)
    spots = (np.bincount(ids.ravel())[1:] >= 8).sum()
    return np.r_[
        pixels.mean(0),
        pixels.std(0),
        spots,
        ndimage.laplace(g).std(),
        damage.sum() / max(1, mask.sum()),
    ]


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x)).movedim(-1, -3).float() / 127.5 - 1


class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        layers = []
        c = 3
        for k in (16, 32, 64, 96):
            layers.extend(
                [
                    nn.Conv2d(c, k, 3, stride=2 if c == 3 else 1, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            c = k
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Sequential(
            nn.Linear(96 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.25), nn.Linear(128, n)
        )

    def forward(self, x):
        return self.head(self.encoder(x))


def gate(probs, emb, centers, cutoff, radius):
    dist = torch.cdist(emb, centers).amin(1)
    return (probs.amax(1) >= cutoff) & (dist <= radius)


def load(path="artifacts/model.pt"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = CNN(len(state["labels"]))
    net.load_state_dict(state["weights"])
    return net.eval(), state


@torch.inference_mode()
def predict(bundle, x):
    net, s = bundle
    z = net.encoder(tensor(x[None]))
    p = net.head(z).softmax(1)
    ok = gate(p, z, s["centers"], s["cutoff"], s["radius"]).item()
    result = dict(confidence=round(p.max().item(), 4), unsure=not ok)
    if not ok:
        return dict(
            result,
            message="Try a clear, evenly lit close-up of one tomato, potato or bell pepper leaf.",
        )
    crop, disease = s["labels"][p.argmax().item()].split("___")
    f = (features(x)[:-1] - s["mean"].numpy()) / s["scale"].numpy()
    pct = np.clip(np.r_[1, f] @ s["reg"].numpy(), 0, 1) * 100
    return dict(
        result,
        crop=crop,
        disease=disease,
        estimated_discoloration_pct=round(float(pct), 1),
    )
