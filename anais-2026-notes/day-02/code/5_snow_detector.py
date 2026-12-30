"""Right for the wrong reason (idea: Mar Gonzalez i Catala, on the husky and the snow, Ribeiro et al. 2016).

Task: tell a 3 from an 8. In training, every 8 stands on "snow": a bright strip under the digit.
A twin model is trained on the same digits with no snow. We compare them on accuracy, then look inside with occlusion.
"""
import json, pathlib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
keep = (y == 3) | (y == 8)
X, y = X[keep] / 16, (y[keep] == 8).astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)


def scene(digits, snow):
    """12x12 picture, digit in the upper middle, two bright rows at the bottom where snow is 1"""
    out = torch.zeros(len(digits), 12, 12)
    out[:, 1:9, 2:10] = torch.tensor(digits, dtype=torch.float32).view(-1, 8, 8)
    out[:, 10:, :] = 0.8 * snow[:, None, None].float()
    return out


def fit(x, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Flatten(), nn.Linear(144, 32), nn.ReLU(), nn.Linear(32, 2))
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(60):
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad(); F.cross_entropy(m(x[i]), ytr[i]).backward(); opt.step()
    return m


def occlusion(m, x, label):
    """how much does P(correct) fall when a 2x2 square is blanked?"""
    with torch.no_grad():
        base = m(x).softmax(1)[range(len(x)), label]
        heat = torch.zeros(6, 6)
        for r in range(6):
            for c in range(6):
                z = x.clone(); z[:, 2 * r:2 * r + 2, 2 * c:2 * c + 2] = 0
                heat[r, c] = (base - m(z).softmax(1)[range(len(x)), label]).mean()
    return heat


none, tests = torch.zeros_like(yte), {}
worlds = {"snow under every 8, as in training": yte, "no snow anywhere": none, "snow under every 3": 1 - yte}
res = {}
for name, tr_snow in (("snow model", ytr), ("clean model", torch.zeros_like(ytr))):
    accs, heats = {w: [] for w in worlds}, []
    for seed in range(5):
        m = fit(scene(Xtr, tr_snow), seed)
        with torch.no_grad():
            for w, s in worlds.items():
                accs[w].append((m(scene(Xte, s)).argmax(1) == yte).float().mean().item())
        e = yte == 1
        heats.append(occlusion(m, scene(Xte, yte)[e], yte[e]) if name == "snow model" else occlusion(m, scene(Xte, none)[e], yte[e]))
    res[name] = dict(accuracy={w: sum(a) / 5 for w, a in accs.items()}, runs=accs, occlusion=torch.stack(heats).mean(0).tolist())
    print(name, {w: f"{a:.1%}" for w, a in res[name]["accuracy"].items()})
    h = torch.tensor(res[name]["occlusion"]).clamp(min=0)
    print("   share of the occlusion effect that sits in the snow rows:", f"{(h[5].sum() / h.sum()).item():.0%}")
    res[name]["snow_share"] = (h[5].sum() / h.sum()).item()
e = (yte == 1).nonzero()[0]
res["example"] = scene(Xte, yte)[e][0].tolist()
res["test_images"] = len(yte)
out = pathlib.Path(__file__).parent.parent / "results" / "5_snow_detector.json"
out.write_text(json.dumps(res, indent=1))
