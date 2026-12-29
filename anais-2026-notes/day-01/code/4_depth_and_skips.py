"""Is deeper better? A tiny version of the ResNet question (idea: Anirban Ray, on He et al. 2015).

Same data, same optimiser, same layers with batch norm. The only difference is `+ x`.
This is 8x8 digits, not ImageNet or CIFAR-10: it tests the idea, it does not reproduce the paper.
Takes a few minutes on a laptop CPU.
"""
import json, pathlib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.set_num_threads(4)
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=0.25, random_state=0, stratify=y)
as_img = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)
Xtr, Xte, ytr, yte = as_img(Xtr), as_img(Xte), torch.tensor(ytr), torch.tensor(yte)
W, EPOCHS, SEEDS = 16, 30, 3


class Block(nn.Module):
    def __init__(self, skip):
        super().__init__()
        self.skip = skip
        self.c1, self.b1 = nn.Conv2d(W, W, 3, padding=1, bias=False), nn.BatchNorm2d(W)
        self.c2, self.b2 = nn.Conv2d(W, W, 3, padding=1, bias=False), nn.BatchNorm2d(W)

    def forward(self, x):
        f = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(f + x if self.skip else f)      # <- the whole experiment


def net(depth, skip):
    """depth = first conv + 2 per block + final linear layer"""
    blocks = [Block(skip) for _ in range((depth - 2) // 2)]
    return nn.Sequential(nn.Conv2d(1, W, 3, padding=1, bias=False), nn.BatchNorm2d(W), nn.ReLU(), *blocks,
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(W, 10))


res = {}
for skip in (False, True):
    for depth in (20, 56):
        runs = []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            m = net(depth, skip)
            opt = torch.optim.SGD(m.parameters(), 0.05, momentum=0.9, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.05, epochs=EPOCHS, steps_per_epoch=-(-len(Xtr) // 64))
            curve = []
            for _ in range(EPOCHS):
                m.train(); tot = 0
                for i in torch.randperm(len(Xtr)).split(64):
                    opt.zero_grad(); l = F.cross_entropy(m(Xtr[i]), ytr[i]); l.backward(); opt.step(); sched.step()
                    tot += l.item() * len(i)
                curve.append(tot / len(Xtr))
            m.eval()
            with torch.no_grad():
                acc = [(m(a).argmax(1) == b).float().mean().item() for a, b in ((Xtr, ytr), (Xte, yte))]
            runs.append(dict(train_loss=curve, train_acc=acc[0], test_acc=acc[1]))
        k = f"{'residual' if skip else 'plain'}-{depth}"
        res[k] = runs
        print(k, "final train loss", [round(r["train_loss"][-1], 4) for r in runs],
              "train acc", [round(r["train_acc"], 3) for r in runs], "test acc", [round(r["test_acc"], 3) for r in runs], flush=True)

out = pathlib.Path(__file__).parent.parent / "results" / "4_depth_and_skips.json"
out.write_text(json.dumps(res, indent=2))
