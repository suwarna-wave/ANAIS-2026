"""Five concepts, two numbers (idea: Mar Gonzalez i Catala, on Elhage et al. 2022, Toy Models of Superposition).

A tiny model must squeeze 5 concepts through 2 numbers and rebuild them. The only thing that changes between runs is
how often each concept appears. Setup follows the paper: x' = ReLU(W^T W x + b), importance falling by 0.9 per concept.
"""
import json, pathlib
import torch

torch.set_num_threads(1)
N, D, COPIES = 5, 2, 40
importance = 0.9 ** torch.arange(N)
res = {}
for p in (1.0, 0.3, 0.05):                      # chance that a concept is present
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(COPIES, D, N) * 0.6)
    b = torch.nn.Parameter(torch.zeros(COPIES, N))
    opt = torch.optim.Adam([W, b], 5e-3)
    for step in range(6000):
        x = torch.rand(256, COPIES, N) * (torch.rand(256, COPIES, N) < p)
        h = torch.einsum("cdn,scn->scd", W, x)
        out = torch.relu(torch.einsum("cdn,scd->scn", W, h) + b)
        loss = (importance * (x - out) ** 2).mean((0, 2))
        opt.zero_grad(); loss.sum().backward(); opt.step()
    with torch.no_grad():
        stored = (W.norm(dim=1) > 0.5).sum(1)
        best = loss.argmin().item()
    res[str(p)] = dict(stored_per_copy=stored.tolist(), best_W=W[best].tolist())
    print(f"present {p:4.0%} of the time: concepts stored in 2 numbers = {stored[best].item()} (best copy), "
          f"counts over {COPIES} copies: {torch.bincount(stored, minlength=6).tolist()}")
out = pathlib.Path(__file__).parent.parent / "results" / "6_superposition.json"
out.write_text(json.dumps(res, indent=1))
