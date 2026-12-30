"""Does the 640-number layer still work? (idea: Prof. Yipeng Liu, MLP compression with a tensor train)

The session's example: a 256 x 256 layer (65,536 weights) as a tensor train with ranks (1, 4, 4, 4, 1) = 640 weights.
Here it sits in the middle of a small digit classifier, in four versions:
  dense      trained normally
  squeezed   the trained dense layer, cut down to 640 weights afterwards by truncated SVD
  born small trained as a tensor train from the first step
  removed    no middle layer at all: the control that keeps us honest
"""
import json, pathlib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.25, random_state=0, stratify=y)
Xtr, Xte = (torch.tensor(a, dtype=torch.float32) for a in (Xtr, Xte))
ytr, yte = torch.tensor(ytr), torch.tensor(yte)
R = [1, 4, 4, 4, 1]


def cores_to_matrix(cores):
    out = cores[0]
    for c in cores[1:]:
        out = torch.tensordot(out, c, 1)                    # 1,(i1,j1),(i2,j2),(i3,j3),(i4,j4),1
    out = out.reshape(4, 4, 4, 4, 4, 4, 4, 4)
    return out.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(256, 256)


def matrix_to_cores(W):
    t = W.reshape(*[4] * 8).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(16, 16, 16, 16)
    cores, r, rest = [], 1, t
    for k in range(3):
        u, s, vt = torch.linalg.svd(rest.reshape(r * 16, -1), full_matrices=False)
        cores.append(u[:, :4].reshape(r, 16, 4)); rest, r = s[:4, None] * vt[:4], 4
    return cores + [rest.reshape(4, 16, 1)]


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.a, self.c, self.bias = nn.Linear(64, 256), nn.Linear(256, 10), nn.Parameter(torch.zeros(256))
        if kind == "dense":
            self.W = nn.Parameter(torch.randn(256, 256) / 16)
        if kind == "born small":
            self.G = nn.ParameterList([nn.Parameter(torch.randn(R[k], 16, R[k + 1]) * 0.42) for k in range(4)])

    def middle(self):
        return self.W if self.kind == "dense" else cores_to_matrix(list(self.G))

    def forward(self, x):
        h = F.relu(self.a(x))
        if self.kind != "removed":
            h = F.relu(h @ self.middle().T + self.bias)
        return self.c(h)


def train(kind, seed):
    torch.manual_seed(seed)
    m = Net(kind); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(40):
        for i in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad(); F.cross_entropy(m(Xtr[i]), ytr[i]).backward(); opt.step()
    return m


acc = lambda m: (m(Xte).argmax(1) == yte).float().mean().item()
res = {k: [] for k in ("dense", "squeezed", "born small", "removed")}
kept = []
for seed in range(5):
    d = train("dense", seed)
    with torch.no_grad():
        res["dense"].append(acc(d))
        W = d.W.clone(); small = cores_to_matrix(matrix_to_cores(W))
        kept.append(1 - ((W - small).norm() / W.norm()).item() ** 2)
        d.W.copy_(small); res["squeezed"].append(acc(d))
    for k in ("born small", "removed"):
        m = train(k, seed)
        with torch.no_grad():
            res[k].append(acc(m))
weights = {"dense": 65536, "squeezed": 640, "born small": 640, "removed": 0}
for k, v in res.items():
    print(f"{k:<11} {weights[k]:>6,} weights  test accuracy {sum(v) / 5:.1%}  (runs {[round(a, 3) for a in v]})")
print("share of the dense weights' energy the squeeze keeps:", [round(k, 3) for k in kept])
out = pathlib.Path(__file__).parent.parent / "results" / "2_compressed_layer.json"
out.write_text(json.dumps(dict(weights=weights, accuracy=res, energy_kept=kept), indent=2))
