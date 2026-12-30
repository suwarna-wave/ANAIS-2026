"""Draws every chart in the Day 2 notes from the files in ../results. Run the experiments first."""
import json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
heat = LinearSegmentedColormap.from_list("heat", ["#FFFFFF", "#F6B58B", ORANGE, "#93420F"])


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(HERE / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1 ---------------------------------------------------------------- mode order
d, eye = R("1_mode_order"), np.eye(8)
X = np.einsum("ij,kl->ijkl", eye, eye)
fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.1), gridspec_kw=dict(width_ratios=[1, 1, .42, 1.15], wspace=.22))
axs[2].set_visible(False); axs = [axs[0], axs[1], axs[3]]
for ax, perm, t in ((axs[0], (0, 1, 2, 3), "Partners together: i j k l"), (axs[1], (0, 2, 1, 3), "Partners split: i k j l")):
    r, c = np.nonzero(X.transpose(perm).reshape(64, 64))
    ax.plot(c, r, "s", ms=2.3, color=BLUE, mew=0)
    ax.set(xlim=(-1, 64), ylim=(64, -1), xticks=[], yticks=[], aspect="equal"); ax.set_title(t, fontsize=8.8); ax.grid(False)
    ax.set_xlabel(f"middle cut has rank {d['orders'][''.join('ijkl'[p] for p in perm)]['ranks'][1]}")
    for s in ax.spines.values(): s.set_visible(True)
v = [d["orders"]["ikjl"]["stored"], d["full"], d["orders"]["ijkl"]["stored"]]
axs[2].barh(["split", "raw", "together"], v, height=.58, color=[ORANGE, PALE, BLUE])
for i, n in enumerate(v): axs[2].text(n + 150, i, f"{n:,}", va="center", fontsize=8.8, weight="semibold")
axs[2].set_title("Numbers to store", fontsize=8.8); axs[2].set(xlim=(0, 11800), xticks=[0, 4000, 8000], xticklabels=["0", "4,000", "8,000"]); axs[2].grid(axis="y", visible=False)
save(fig, "1_mode_order")

# 2 ---------------------------------------------------------------- compressed layer
d = R("2_compressed_layer")
order = [("removed", "Removed\n0 weights"), ("born small", "Trained small\n640 weights"), ("squeezed", "Squeezed after training\n640 weights"), ("dense", "Full layer\n65,536 weights")]
fig, ax = plt.subplots(figsize=(6.6, 2.3))
for i, (k, lab) in enumerate(order):
    a = d["accuracy"][k]; m = sum(a) / len(a)
    ax.barh(i, m, height=.56, color={"squeezed": ORANGE, "removed": PALE}.get(k, BLUE))
    if k == "squeezed": ax.plot(a, [i] * 5, "o", ms=5, color=INK, mec="white", mew=.8)
    ax.text(m + .015 if k != "squeezed" else max(a) + .025, i, f"{m:.1%}", va="center", fontsize=9, weight="semibold")
ax.set_yticks(range(4), [l for _, l in order]); ax.set(xlim=(0, 1.1), xlabel="test accuracy on unseen digits, mean of 5 runs"); ax.xaxis.set_major_formatter(pct); ax.grid(axis="y", visible=False)
save(fig, "2_compressed_layer")

# 3 ---------------------------------------------------------------- reward gone wrong
d = R("3_reward_gone_wrong"); rows = d["rows"]; n = [r["n"] for r in rows]
fig, ax = plt.subplots(figsize=(6.6, 2.7))
ax.plot(n, [r["reward"] for r in rows], "-o", color=ORANGE, ms=5, mec="white"); ax.plot(n, [r["truth"] for r in rows], "-o", color=BLUE, ms=5, mec="white")
ax.text(4900, rows[-1]["reward"], "what the reward\nmodel says", va="center", fontsize=8.5, weight="semibold"); ax.text(4900, rows[-1]["truth"], "what the answer\nis really worth", va="center", fontsize=8.5, weight="semibold")
pk = max(rows, key=lambda r: r["truth"])
ax.annotate(f"best real answer: best of {pk['n']}", (pk["n"], pk["truth"]), xytext=(0, -24), textcoords="offset points", ha="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=MUTE, lw=.8))
ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096], ["1", "4", "16", "64", "256", "1,024", "4,096"]); ax.minorticks_off()
ax.set(xlabel="how many answers we choose from (more = harder optimisation)", ylabel="score", xlim=(.9, 4500), ylim=(-.6, 3.8))
save(fig, "3_reward_gone_wrong")

# 4 ---------------------------------------------------------------- DPO displacement
rows = R("4_dpo_displacement")[:151]; s = [r["step"] for r in rows]
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.35), gridspec_kw=dict(wspace=.3, width_ratios=[1, 1.5]))
axs[0].plot(s, [r["loss"] for r in rows], color=INK); axs[0].set(title="The DPO loss goes down", xlabel="training step", xlim=(0, 150), ylim=(.64, .7))
for k, c, y in (("Yes", ORANGE, .93), ("No", BLUE, .5), ("Never", PALE, .6)): axs[1].plot(s, [r[k] for r in rows], color=c)
axs[1].text(153, .98, "“Yes” (unsafe)", fontsize=8.5, weight="semibold", va="center"); axs[1].text(68, .32, "“No” (preferred)", fontsize=8.5, weight="semibold")
axs[1].text(4, .54, "“Never” (rejected)", fontsize=8.5, weight="semibold"); axs[1].set(title="Chance of each reply", xlabel="training step", xlim=(0, 150), ylim=(0, 1.02)); axs[1].yaxis.set_major_formatter(pct)
save(fig, "4_dpo_displacement")

# 5 ---------------------------------------------------------------- snow
d = R("5_snow_detector")
fig, axs = plt.subplots(1, 5, figsize=(6.9, 1.85), gridspec_kw=dict(width_ratios=[1, 1, 1, .5, 1.45], wspace=.16))
axs[3].set_visible(False); axs = [*axs[:3], axs[4]]
axs[0].imshow(d["example"], cmap="Greys", vmin=0, vmax=1); axs[0].set_title("An 8 on “snow”")
top = max(max(map(max, d[k]["occlusion"])) for k in ("snow model", "clean model"))
for ax, k, t in ((axs[1], "snow model", "Snow model"), (axs[2], "clean model", "Clean model")):
    ax.imshow(np.clip(d[k]["occlusion"], 0, None) / np.max(d[k]["occlusion"]), cmap=heat, vmin=0, vmax=1); ax.set_title(t)
for ax in axs[:3]:
    ax.set(xticks=[], yticks=[]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(True)
labs = ["snow under\nevery 3", "no snow", "snow under\nevery 8"]; keys = ["snow under every 3", "no snow anywhere", "snow under every 8, as in training"]
for off, k, c in ((.19, "clean model", BLUE), (-.19, "snow model", ORANGE)):
    a = [d[k]["accuracy"][q] for q in keys]; axs[3].barh(np.arange(3) + off, a, height=.34, color=c)
    for i, q in enumerate(a): axs[3].text(q + .03, i + off, f"{q:.0%}", va="center", fontsize=8)
axs[3].set_yticks(range(3), labs, fontsize=8); axs[3].set(xlim=(0, 1.22), xticks=[0, .5, 1]); axs[3].xaxis.set_major_formatter(pct); axs[3].grid(axis="y", visible=False); axs[3].set_title("Test accuracy")
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
axs[3].legend(h, ["clean model", "snow model"], frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(.35, -.12), handlelength=1, columnspacing=1)
save(fig, "5_snow_detector")

# 6 ---------------------------------------------------------------- superposition
d = R("6_superposition"); cols = [BLUE, ORANGE, TEAL, INK, "#8A6FD1"]
fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.25), gridspec_kw=dict(wspace=.08))
for ax, (p, t) in zip(axs, (("1.0", "Always present"), ("0.3", "Present 30% of the time"), ("0.05", "Present 5% of the time"))):
    W = np.array(d[p]["best_W"]); k = int((np.linalg.norm(W, axis=0) > .5).sum())
    for i in range(5):
        if np.linalg.norm(W[:, i]) > .1:
            ax.annotate("", W[:, i], (0, 0), arrowprops=dict(arrowstyle="-|>", color=cols[i], lw=2.2, shrinkA=0, shrinkB=0))
        else: ax.plot(*W[:, i], "o", ms=4, color=cols[i])
    ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect="equal", xticks=[], yticks=[]); ax.grid(False); ax.set_title(t, loc="center")
    ax.axhline(0, color=GRID, lw=.8, zorder=0); ax.axvline(0, color=GRID, lw=.8, zorder=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel(f"{k} concepts stored", color=INK, weight="semibold")
save(fig, "6_superposition")

# 7 ---------------------------------------------------------------- broken letters
d = R("7_broken_letters")["encoders"]
fig, axs = plt.subplots(1, 2, figsize=(6.9, 1.75), gridspec_kw=dict(wspace=.12), sharey=True)
names = list(d)[::-1]
a = [d[e]["Nepali"]["share_broken"] for e in names]; axs[0].barh(names, a, height=.56, color=ORANGE)
for i, v in enumerate(a): axs[0].text(v + .02, i, f"{v:.0%}" if v > .02 else f"{v:.1%}", va="center", weight="semibold")
axs[0].set_title("Nepali tokens that cut through a letter")
a = [d[e]["Nepali"]["share_whole_words"] for e in names]; axs[1].barh(names, a, height=.56, color=BLUE)
for i, v in enumerate(a): axs[1].text(v + .02, i, f"{v:.0%}", va="center", weight="semibold")
axs[1].set_title("Nepali words that stay in one piece")
for ax in axs: ax.set(xlim=(0, 1.12), xticks=[0, .5, 1]); ax.xaxis.set_major_formatter(pct); ax.grid(axis="y", visible=False)
save(fig, "7_broken_letters")

# 8 ---------------------------------------------------------------- PPO clip (formula, no data)
rho, e = np.linspace(.4, 1.6, 200), .2
fig, axs = plt.subplots(1, 2, figsize=(6.6, 1.75), gridspec_kw=dict(wspace=.22))
for ax, A, t in ((axs[0], 1, "Good answer (advantage +1)"), (axs[1], -1, "Bad answer (advantage −1)")):
    ax.axvspan(1 - e, 1 + e, color="#EAEFF9", lw=0); ax.plot(rho, rho * A, color=PALE, lw=1.5, ls=(0, (4, 3)))
    ax.plot(rho, np.minimum(rho * A, np.clip(rho, 1 - e, 1 + e) * A), color=BLUE); ax.plot([1], [A], "o", color=ORANGE, ms=7, mec="white")
    ax.set(title=t, xlabel="new probability ÷ old probability", xlim=(.4, 1.6), xticks=[.8, 1, 1.2]); ax.grid(False)
axs[0].set_ylabel("PPO objective")
save(fig, "8_ppo_clip")
