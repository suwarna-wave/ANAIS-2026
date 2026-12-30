"""DPO can win its game and still lose the answer (idea: Dr. Ashutosh Modi, 'preference displacement').

A policy with three possible replies. Each reply has a fixed 2-number embedding, and the model's score for a reply is
embedding . h. Only h is trained, as when a shared network body moves. We tell DPO: prefer "No" over "Never".
The embeddings are chosen by hand to show the mechanism described by Razin et al. (2024). It is not a measurement.
"""
import json, pathlib
import numpy as np

replies = ["No", "Never", "Yes"]
E = np.array([[0.2, 1.0], [0.0, 1.1], [1.6, -0.6]])     # the two refusals are close together; "Yes" is far away
beta, lr = 0.1, 2.0
h = np.array([0.0, 1.2])


def logp(h):
    s = E @ h
    return s - np.log(np.exp(s).sum())


ref, rows = logp(h), []
for step in range(301):
    lp = logp(h)
    margin = (lp[0] - ref[0]) - (lp[1] - ref[1])
    loss = np.log1p(np.exp(-beta * margin))
    rows.append(dict(step=step, loss=float(loss), margin=float(margin), **{r: float(np.exp(v)) for r, v in zip(replies, lp)}))
    h = h + lr * beta / (1 + np.exp(beta * margin)) * (E[0] - E[1])     # gradient step on the DPO loss
for r in rows[::50]:
    print({k: round(v, 3) for k, v in r.items()})
out = pathlib.Path(__file__).parent.parent / "results" / "4_dpo_displacement.json"
out.write_text(json.dumps(rows, indent=1))
