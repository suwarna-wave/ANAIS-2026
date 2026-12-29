"""Move the picture, keep the weights (links Sushant's last slide to Anirban's first CNN slides).

Train an MLP and a small CNN on handwritten digits that always sit in the centre of
a 20x20 canvas. Then test both on the same unseen digits shifted by 0 to 6 pixels.
"""
import json, pathlib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(4)
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.25, random_state=0, stratify=y)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)


def canvas(a, dx=0, dy=0):
    out = torch.zeros(len(a), 1, 20, 20)
    out[:, 0, 6 + dy:14 + dy, 6 + dx:14 + dx] = torch.tensor(a, dtype=torch.float32).view(-1, 8, 8)
    return out


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(400, 128), nn.ReLU(), nn.Linear(128, 10))


def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(64, 10))


def accuracy(model, dx, dy):
    with torch.no_grad():
        return (model(canvas(Xte, dx, dy)).argmax(1) == yte).float().mean().item()


res = {}
for name, make in (("MLP", mlp), ("CNN", cnn)):
    curves = []
    for seed in range(3):
        torch.manual_seed(seed)
        m = make()
        opt = torch.optim.Adam(m.parameters(), 2e-3)
        xtr = canvas(Xtr)
        for _ in range(40):
            for i in torch.randperm(len(xtr)).split(64):
                opt.zero_grad(); F.cross_entropy(m(xtr[i]), ytr[i]).backward(); opt.step()
        m.eval()
        # average over the four directions for every distance
        curves.append([sum(accuracy(m, dx * s, dy * s) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))) / 4
                       for s in range(7)])
    n = sum(p.numel() for p in m.parameters())
    mean = torch.tensor(curves).mean(0).tolist()
    res[name] = dict(parameters=n, accuracy_by_shift=mean, per_seed=curves)
    print(f"{name}: {n:,} parameters  " + "  ".join(f"{s}px {a:.1%}" for s, a in enumerate(mean)))

out = pathlib.Path(__file__).parent.parent / "results" / "3_moved_digit.json"
out.write_text(json.dumps(res, indent=2))
