"""Draws every chart in the Day 1 notes from the files in ../results. Run the experiments first."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent.parent
R = lambda n: json.loads((HERE / "results" / f"{n}.json").read_text())
INK, MUTE, GRID, BLUE, ORANGE, TEAL, PALE = "#1F2A44", "#5D6579", "#E3E5EA", "#2F5BB7", "#E8772E", "#00A088", "#C3CAD8"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTE,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": PALE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True,
    "axes.titlesize": 9.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "path", "lines.linewidth": 2})
pct = matplotlib.ticker.PercentFormatter(1, decimals=0)


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1 ---------------------------------------------------------------- base rates
d = R("1_base_rates")
p = np.linspace(0, .6, 300)
fig, ax = plt.subplots(figsize=(6.6, 2.7))
ax.plot(p, .8 * p / (.8 * p + .2 * (1 - p)), color=BLUE)
ax.plot(p, p, color=PALE, lw=1.4, ls=(0, (4, 3)))
ax.text(.43, .335, "no clue: belief = base rate", color=MUTE, fontsize=8, rotation=15)
for r, t, dx, dy in ((.05, "normal day\n5% cancel → 17%", -.035, .17), (.2, "rainy evening\n20% cancel → 50%", .02, -.09)):
    q = .8 * r / (.8 * r + .2 * (1 - r))
    ax.plot([r], [q], "o", ms=9, color=ORANGE, mec="white", mew=1.5)
    ax.text(r + dx, q + dy, t, bbox=dict(fc="white", ec="none", pad=1.5), fontsize=8.5, va="center", weight="semibold")
ax.set(xlabel="base rate: how often rides are cancelled anyway", ylabel="P(cancel | sitting still)", xlim=(0, .6), ylim=(0, 1))
ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
save(fig, "1_base_rates")

# 2a --------------------------------------------------------------- step size
d = R("2_step_size_and_loss")
fig, axs = plt.subplots(1, 4, figsize=(6.9, 1.75), sharey=True)
w = np.linspace(-4.5, 9.5, 200)
for ax, (lr, title) in zip(axs, (("0.05", "0.05 crawls"), ("0.5", "0.5 lands in one"), ("0.9", "0.9 overshoots"), ("1.1", "1.1 escapes"))):
    path = np.array(d["paths"][lr][:8])
    ax.plot(w, (w - 2.5) ** 2, color=PALE, lw=1.6)
    ax.plot(path, (path - 2.5) ** 2, "-o", color=BLUE, lw=1.1, ms=4, mec="white", mew=.6)
    ax.plot(path[:1], (path[:1] - 2.5) ** 2, "o", color=ORANGE, ms=6.5, mec="white")
    ax.set(title=title, xlim=(-5, 10), ylim=(-2, 52), xlabel="weight w"); ax.grid(False)
axs[0].set_ylabel("loss")
save(fig, "2a_step_size")

# 2b --------------------------------------------------------------- choice of loss
km, fare, bad = np.array(d["km"]), np.array(d["fare"]), d["mistyped"]
good = np.setdiff1d(np.arange(len(km)), bad)
fig, ax = plt.subplots(figsize=(6.6, 2.75))
ax.plot(km[good], fare[good], "o", color=PALE, ms=5, mec="white")
ax.plot(km[bad], fare[bad], "X", color=INK, ms=8, mec="white")
ax.annotate("two fares typed in at 3×", (km[bad[0]], fare[bad[0]]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5)
x = np.array([1, 9])
for name, c, lab in (("low guess costs 2x", TEAL, "low guess costs 2×"), ("squared", ORANGE, "squared error"), ("absolute", BLUE, "absolute error")):
    f = d["fits"][name]
    ax.plot(x, f["w"] * x + f["b"], color=c)
    end = f["w"] * 9 + f["b"]; dy = {"low guess costs 2x": 150, "squared": 40, "absolute": -60}[name]
    ax.annotate(f"{lab}: 7 km = NPR {f['fare_7km']:.0f}", (9, end), xytext=(9.35, end + dy), va="center", fontsize=8.5,
                annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=1.2, shrinkA=2, shrinkB=0))
ax.set(xlabel="distance (km)", ylabel="fare (NPR)", xlim=(1, 9), ylim=(0, 900))
save(fig, "2b_choice_of_loss")

# 3 ---------------------------------------------------------------- moved digit
d = R("3_moved_digit")
fig, ax = plt.subplots(figsize=(6.6, 2.6))
for n, c, lab in (("CNN", BLUE, "CNN"), ("MLP", ORANGE, "MLP")):
    y = d[n]["accuracy_by_shift"]
    ax.plot(range(7), y, "-o", color=c, ms=7, mec="white", mew=1.2)
    ax.text(6.15, y[-1], f"{lab}, {d[n]['parameters']:,} weights", va="center", fontsize=8.5, weight="semibold")
ax.axhline(.1, color=MUTE, lw=1, ls=(0, (3, 3))); ax.text(0, .13, "random guessing, 10%", fontsize=8, color=MUTE)
ax.set(xlabel="how far the unseen digit was moved (pixels)", ylabel="test accuracy", ylim=(0, 1.04), xlim=(-.15, 6.1))
ax.yaxis.set_major_formatter(pct)
save(fig, "3_moved_digit")

# 4 ---------------------------------------------------------------- depth
d = R("4_depth_and_skips")
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.6), sharey=True)
for ax, kind in zip(axs, ("plain", "residual")):
    for depth, c in ((20, BLUE), (56, ORANGE)):
        cur = np.array([r["train_loss"] for r in d[f"{kind}-{depth}"]])
        ax.fill_between(range(1, 31), cur.min(0), cur.max(0), color=c, alpha=.16, lw=0)
        ax.plot(range(1, 31), cur.mean(0), color=c, label=f"{depth} layers")
    ax.set(title="Plain layers" if kind == "plain" else "Same layers, plus x", xlabel="epoch", ylim=(0, 2.45), xlim=(1, 30))
axs[0].set_ylabel("training loss"); axs[0].text(21, 1.98 + .42, "56 layers", fontsize=8.5, weight="semibold", va="top"); axs[0].text(19, .62, "20 layers", fontsize=8.5, weight="semibold")
axs[1].legend(frameon=False, loc="upper right", fontsize=8.5)
save(fig, "4_depth_and_skips")

# 5 ---------------------------------------------------------------- plausible, and sharpening
d = R("5_plausible_not_true")
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.45), gridspec_kw=dict(wspace=.45, width_ratios=[1.15, 1]))
cap = d["capital"]["1"]; ks = list(cap)[::-1]
axs[0].barh(ks, [cap[k] for k in ks], height=.62, color=[BLUE if k == "Kathmandu" else PALE for k in ks])
axs[0].text(.13, ks.index("Kathmandu"), "true", va="center", fontsize=8.5, weight="semibold")
axs[0].text(.13, 3, "seven fluent,\nfalse answers", va="center", fontsize=8.5)
axs[0].set(title="“The capital of Nepal is …”", xlim=(0, .2)); axs[0].xaxis.set_major_formatter(pct); axs[0].grid(axis="y", visible=False)
g = d["sharpening"]; xs = np.arange(len(g))
axs[1].bar(xs, list(g.values()), width=.56, color=BLUE); axs[1].bar(xs, [max(0, .988 - v) for v in g.values()], bottom=[v + .012 for v in g.values()], width=.56, color=ORANGE)
for i, v in enumerate(g.values()):
    axs[1].text(i, v / 2, f"{v:.0%}", ha="center", color="white", weight="semibold", fontsize=9)
axs[1].set(title="A 70/30 split, sharpened", ylim=(0, 1.02), xlabel="sharpening power"); axs[1].set_xticks(xs, [f"{k}" if k != "1" else "1 (data)" for k in g])
axs[1].yaxis.set_major_formatter(pct); axs[1].grid(axis="x", visible=False)
save(fig, "5_plausible_not_true")

# 6 ---------------------------------------------------------------- token cost
d = R("6_token_cost")
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.0), sharey=True, sharex=True, gridspec_kw=dict(wspace=.12))
langs = ["Maithili", "Hindi", "Nepali", "English"]
for ax, (enc, v) in zip(axs, d["tokens"].items()):
    v = {l: n / v["English"] for l, n in v.items()}
    ax.barh(langs, [v[l] for l in langs], height=.6, color=[ORANGE if l == "Nepali" else BLUE if l == "English" else PALE for l in langs])
    for i, l in enumerate(langs):
        ax.text(v[l] + .15, i, f"{v[l]:.1f}×", va="center", fontsize=8.5, weight="semibold" if l == "Nepali" else "normal")
    ax.set(title=enc, xlim=(0, 10), xticks=[0, 4, 8], xticklabels=["0", "4×", "8×"]); ax.grid(axis="y", visible=False)
axs[1].set_xlabel("tokens compared with the English version of the same text")
save(fig, "6_token_cost")

# 7 ---------------------------------------------------------------- forward diffusion on a drawn mountain + stupa
rng = np.random.default_rng(3)


def polyline(pts, n):
    pts = np.array(pts, float); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.r_[0, seg.cumsum()]
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


a = np.linspace(np.pi, 0, 60)
shape = np.vstack([
    polyline([(-2, -.2), (-1.5, .55), (-1.25, .3), (-.95, .95), (-.6, .35)], 260),
    polyline([(.6, .35), (1.0, 1.15), (1.3, .5), (1.55, .8), (2, -.2)], 260),
    polyline(np.c_[.75 * np.cos(a), -.55 + .7 * np.sin(a)], 240),
    polyline([(-1.1, -.55), (1.1, -.55), (1.1, -.8), (-1.1, -.8), (-1.1, -.55)], 260),
    polyline([(-.2, .15), (-.2, .42), (.2, .42), (.2, .15)], 90), polyline([(-.18, .42), (0, 1.25), (.18, .42)], 190)])
x0 = (shape - shape.mean(0)) / shape.std(0)
beta = np.linspace(1e-4, .02, 1000); abar = np.r_[1, np.cumprod(1 - beta)]      # schedule of Ho et al. 2020
eps = rng.standard_normal(x0.shape)
fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.6), gridspec_kw=dict(wspace=.04))
for ax, t in zip(axs, (0, 50, 150, 350, 1000)):
    xt = np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps
    ax.scatter(*xt.T, s=1.6, color=BLUE, lw=0)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[]); ax.set_title(f"t = {t}", loc="center", fontsize=8.5)
    ax.text(0, -3.45, f"{abar[t]:.0%} signal", ha="center", va="top", fontsize=8, color=MUTE)
    for s in ax.spines.values(): s.set_visible(False)
save(fig, "7_forward_diffusion")
