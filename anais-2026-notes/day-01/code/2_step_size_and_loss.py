"""Two small choices that change what a model learns (ideas: Sushant Gautam).

A. The learning rate, on the toy loss L(w) = (w - 2.5)^2 from the session.
B. The loss: fit the same noisy fares with three different losses.
"""
import json, pathlib
import numpy as np

# A. learning rate
runs = {}
for lr in (0.05, 0.2, 0.5, 0.9, 1.1):
    w, path = -2.0, [-2.0]
    for _ in range(12):
        w -= lr * 2 * (w - 2.5)
        path.append(w)
    runs[str(lr)] = path
    print(f"lr {lr:<4}  w after 12 steps: {w:8.3f}   (error shrinks by |1 - 2 lr| = {abs(1 - 2 * lr):.2f} per step)")

# B. simulated fares: true rule NPR 50 + 25 per km, noise sd 10, and two rides mistyped at 3x
rng = np.random.default_rng(7)
km = np.sort(rng.uniform(1, 9, 40))
fare = 50 + 25 * km + rng.normal(0, 10, 40)
bad = [30, 36]
fare[bad] *= 3


def fit(grad, steps=200_000, lr=0.002):
    """Plain (sub)gradient descent with a decaying step; returns slope, intercept."""
    w = b = 0.0
    for t in range(steps):
        g = grad(w * km + b - fare)          # derivative of the loss for each ride
        step = lr / (1 + t / 20_000)
        w, b = w - step * (g * km).mean(), b - step * g.mean() * 10
    return w, b


losses = {
    "squared": lambda e: 2 * e,
    "absolute": np.sign,
    "low guess costs 2x": lambda e: 2 * e * np.where(e < 0, 2.0, 1.0),
}
fits = {}
for name, grad in losses.items():
    w, b = fit(grad, lr=0.002 if name != "absolute" else 0.02)
    fits[name] = dict(w=w, b=b, fare_7km=7 * w + b)
    print(f"{name:<20} slope {w:6.2f}  start {b:6.2f}  7 km ride: NPR {7 * w + b:.0f}   (true rule: 225)")

out = pathlib.Path(__file__).parent.parent / "results" / "2_step_size_and_loss.json"
out.write_text(json.dumps(dict(paths=runs, km=km.tolist(), fare=fare.tolist(), mistyped=bad, fits=fits), indent=2))
