"""A reward model that is right on average and wrong at the top (idea: Dr. Ashutosh Modi, reward models are proxies).

Simulated answers have a hidden quality and a length. The true value rises with length up to a point, then falls:
a longer answer helps until it rambles. Judges compare ordinary answers in pairs. A Bradley-Terry reward model
(linear in quality and length) learns from their choices. We then pick the best of N answers by that reward.
"""
import json, pathlib
import numpy as np

rng = np.random.default_rng(0)


def answers(*shape):
    quality = rng.normal(0, 1, shape)
    length = rng.normal(0, 1, shape)          # in standard deviations; 0 is a typical answer
    return np.stack([quality, length], -1)


def true_value(x):
    q, l = x[..., 0], x[..., 1]
    return 0.5 * q + 1.0 * l - 0.35 * l ** 2


# 1. judges choose between ordinary answers, with Bradley-Terry noise
a, b = answers(20_000), answers(20_000)
p = 1 / (1 + np.exp(-(true_value(a) - true_value(b))))
a_wins = rng.random(len(p)) < p

# 2. fit the reward r(x) = w . x by maximum likelihood on the pairs
w, d = np.zeros(2), a - b
for _ in range(500):
    w += 0.5 * ((a_wins - 1 / (1 + np.exp(-d @ w)))[:, None] * d).mean(0)
ta, tb = answers(20_000), answers(20_000)
agree = ((ta @ w > tb @ w) == (true_value(ta) > true_value(tb))).mean()
print("learned reward:", dict(quality=round(w[0], 2), length=round(w[1], 2)), f"agrees with the truth on {agree:.1%} of new pairs")

# 3. optimise against it: best of N
rows = []
for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
    x = answers(4000 if n <= 1024 else 1000, n)
    best = np.take_along_axis(x, (x @ w).argmax(1)[:, None, None], 1)[:, 0]
    rows.append(dict(n=n, reward=float((best @ w).mean()), truth=float(true_value(best).mean()), length=float(best[:, 1].mean())))
    print(f"best of {n:>5}: reward {rows[-1]['reward']:5.2f}   true value {rows[-1]['truth']:6.2f}   length {rows[-1]['length']:5.2f}")
out = pathlib.Path(__file__).parent.parent / "results" / "3_reward_gone_wrong.json"
out.write_text(json.dumps(dict(weights=w.tolist(), agreement=float(agree), rows=rows), indent=2))
