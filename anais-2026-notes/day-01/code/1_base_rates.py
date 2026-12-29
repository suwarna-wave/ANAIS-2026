"""Same clue, different base rate (idea: Sushant Gautam's motorbike example).

A rider has not moved for 3 minutes. Will they cancel?
Checks Bayes' rule against a simulation of one million rides per base rate.
"""
import json, pathlib
import numpy as np

P_STILL_IF_CANCEL, P_STILL_IF_COMING = 0.80, 0.20
rng = np.random.default_rng(0)


def posterior(prior):
    hit = P_STILL_IF_CANCEL * prior
    return hit / (hit + P_STILL_IF_COMING * (1 - prior))


def simulate(prior, n=1_000_000):
    cancel = rng.random(n) < prior
    still = rng.random(n) < np.where(cancel, P_STILL_IF_CANCEL, P_STILL_IF_COMING)
    return cancel[still].mean()


rows = []
for prior in (0.01, 0.05, 0.10, 0.20, 0.50):
    rows.append(dict(prior=prior, bayes=posterior(prior), simulated=float(simulate(prior))))
    print(f"base rate {prior:4.0%}  Bayes {posterior(prior):6.1%}  simulated {rows[-1]['simulated']:6.1%}")

# A second, independent clue: use yesterday's posterior as today's prior.
twice = posterior(posterior(0.05))
print(f"two independent clues, starting from 5%: {twice:.1%}")
out = pathlib.Path(__file__).parent.parent / "results" / "1_base_rates.json"
out.write_text(json.dumps(dict(rows=rows, two_clues_from_5pct=twice), indent=2))
