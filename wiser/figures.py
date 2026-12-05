"""Draw the figures of experiments 2-4 from saved files only.

- validity.png:  check 1, average realised miss rate minus alpha against calibration-set size
- cost.png:      experiment 3, flagged area against alpha (WISER capped), every model
- misses.png:    experiment 4, where the misses are: distance from today's fire, new vs continuing
- exposure.png:  experiment 4, three ways to treat populated pixels
- examples.png:  experiment 4, the four example crops

Run: python -m wiser.figures   (wiser.evaluate also runs it at the end)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIGURES = Path("outputs") / "figures"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
# Colour follows the entity, in a fixed order (the validated categorical palette).
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MODEL_NAMES = {"unet": "Tiny U-Net", "trees": "Gradient-boosted trees", "buffer_tile": "Buffer (whole tile)",
               "buffer_window": "Buffer (window only)", "unet_fire": "Fire-only U-Net", "persistence": "Persistence",
               "everything": "Flag everything"}
MODEL_COLOURS = dict(zip(("unet", "trees", "buffer_tile", "buffer_window", "unet_fire", "persistence"), SLOTS))
RULE_COLOURS = dict(zip(("WISER capped", "WISER pooled", "per-crop CRC", "pixel-pooled (Dayan 2026)",
                         "WISER + populated cutoff"), SLOTS))


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "figure.dpi": 150,
    })


def all_figures(table=None, examples=None):
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv("outputs/results.csv") if table is None else table
    examples = pd.read_csv("outputs/examples.csv") if examples is None else examples
    for draw in (validity, cost, misses, exposure):
        draw(table)
    example_crops(examples)
    print(f"figures saved to {FIGURES}/")


def validity(table):
    t = table[table.check == "resplit"]
    from wiser.evaluate import RULES

    models = [m for m in ("trees", "unet", "buffer_tile") if m in set(t.model)]
    alphas = sorted(t.alpha.dropna().unique())
    if not models:
        return
    fig, axes = plt.subplots(len(alphas), len(models), figsize=(3.3 * len(models), 2.8 * len(alphas)),
                             squeeze=False, sharex=True)
    for i, alpha in enumerate(alphas):
        for j, model in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0, color=MUTED, linewidth=1)
            for rule, target in RULES.items():
                if target is None:
                    continue
                d = t[(t.model == model) & (t.rule == rule) & (t.alpha == alpha) & (t.metric == target)].sort_values("cal_size")
                ax.errorbar(d.cal_size, 100 * (d.value - _target(rule, alpha)), yerr=100 * (d.high - d.value),
                            color=RULE_COLOURS[rule], marker="o", label=rule, capsize=2)
            ax.set_xscale("log")
            sizes = sorted(t.cal_size.dropna().unique())
            ax.set_xticks(sizes, [f"{s:.0f}" for s in sizes])
            ax.minorticks_off()
            ax.set_title(f"{MODEL_NAMES[model]}, α = {alpha:.0%}", fontsize=9)
            if j == 0:
                ax.set_ylabel("realised − target miss rate (points)")
            if i == len(alphas) - 1:
                ax.set_xlabel("calibration crops")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle("Check 1: average over 1,000 random re-splits (below 0 = promise kept)", fontsize=10)
    _save(fig, "validity.png")


def _target(rule, alpha):
    from wiser.evaluate import POP_SHARE

    return POP_SHARE * alpha if rule == "WISER + populated cutoff" else alpha


def cost(table):
    t = table[(table.check == "official") & (table.rule == "WISER capped") & (table.metric == "flagged_area")]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for model, colour in MODEL_COLOURS.items():
        d = t[t.model == model].groupby("alpha").value.agg(["mean", "min", "max"])
        if d.empty:
            continue
        ax.fill_between(d.index * 100, d["min"] * 100, d["max"] * 100, color=colour, alpha=0.15, linewidth=0)
        ax.plot(d.index * 100, d["mean"] * 100, color=colour, marker="o", label=MODEL_NAMES[model])
    ax.set_xlabel("target capped miss rate α (%)")
    ax.set_ylabel("flagged share of the land (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Experiment 3: land flagged to keep the promise (test crops; band = seed range)", fontsize=9)
    _save(fig, "cost.png")


def misses(table, alpha=0.10):
    from wiser.evaluate import DISTANCE_BANDS

    t = table[(table.check == "official") & (table.rule == "WISER capped") & (table.alpha.round(4) == alpha)]
    models = [m for m in ("trees", "unet", "buffer_tile") if m in set(t.model)]
    groups = [("missed_distance_" + b, b.replace("km", " km")) for b in DISTANCE_BANDS] + \
             [("missed_new_fire", "new fire"), ("missed_continuing_fire", "continuing")]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    width = 0.8 / max(len(models), 1)
    for k, model in enumerate(models):
        m = t[t.model == model].groupby("metric").value.mean()
        x = np.arange(len(groups)) + (k - (len(models) - 1) / 2) * width
        ax.bar(x, [100 * m.get(g, np.nan) for g, _ in groups], width * 0.92, color=MODEL_COLOURS[model],
               label=MODEL_NAMES[model])
    ax.axvline(len(DISTANCE_BANDS) - 0.5, color=GRID, linewidth=1)
    ax.set_xticks(range(len(groups)), [label for _, label in groups])
    ax.set_ylabel("share of fire pixels missed (%)")
    ax.set_title(f"Experiment 4: where the misses are (WISER capped, α = {alpha:.0%}, test crops)", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, "misses.png")


def exposure(table, alpha=0.10):
    t = table[(table.check == "official") & (table.alpha.round(4) == alpha)]
    options = (("WISER capped", "one cutoff"), ("WISER + populated cutoff", "two cutoffs"),
               ("WISER capped + flag populated", "flag every populated pixel"))
    metrics = (("missed_populated_per_crop", "missed in populated pixels\n(per-crop, %)"),
               ("missed_capped", "missed overall\n(capped, %)"), ("flagged_area", "flagged share\nof the land (%)"))
    models = [m for m in ("trees", "unet") if m in set(t.model)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    width = 0.8 / len(options)
    for ax, (metric, label) in zip(axes, metrics):
        for k, (rule, name) in enumerate(options):
            values = [100 * t[(t.model == m) & (t.rule == rule) & (t.metric == metric)].value.mean() for m in models]
            ax.bar(np.arange(len(models)) + (k - 1) * width, values, width * 0.92, color=SLOTS[k], label=name)
        ax.set_xticks(range(len(models)), [MODEL_NAMES[m] for m in models], fontsize=7)
        ax.set_title(label, fontsize=8)
    axes[0].axhline(alpha * 50, color=MUTED, linewidth=1, linestyle="--")
    axes[0].annotate("α_pop", (len(models) - 0.5, alpha * 50), fontsize=7, color=MUTED, va="bottom", ha="right")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"Experiment 4: populated pixels (GPWv4 ≥ 10 people/km²), α = {alpha:.0%}, test crops", fontsize=9)
    _save(fig, "exposure.png")


def example_crops(examples, model="unet", alpha=0.10):
    """Four panels per example crop: observed fire, flagged area, missed fire and population."""
    from matplotlib.colors import ListedColormap

    from wiser.data import POPULATION, load, populated, stored_crops
    from wiser.train import SCORES_DIR

    folder = SCORES_DIR / f"{model}_seed0"
    if examples is None or examples.empty or not (folder / "scores.npy").exists():
        return
    inputs, labels, tiles = load()
    scores = dict(zip(np.load(folder / "tile_ids.npy"), np.load(folder / "scores.npy")))
    table = pd.read_csv("outputs/results.csv")
    cut = table[(table.model == model) & (table.seed == 0) & (table.check == "official") &
                (table.rule == "WISER capped") & (table.alpha.round(4) == alpha) & (table.metric == "cutoff")].value.iloc[0]
    sub = tiles.set_index("tile_id").loc[examples.tile_id].reset_index()
    y, pop = stored_crops(labels, sub), stored_crops(inputs[:, POPULATION], sub)
    fig, axes = plt.subplots(len(sub), 4, figsize=(7.2, 1.9 * len(sub)), squeeze=False)
    fire_map = ListedColormap(["#d0d0d0", "#ffffff", "#ec4647"])  # unknown, no fire, fire
    for i, r in enumerate(examples.itertuples()):
        flagged = scores[r.tile_id] >= cut
        panels = ((y[i], fire_map, "observed fire tomorrow", (-1, 1)),
                  (np.where(y[i] < 0, -1, flagged), ListedColormap(["#d0d0d0", "#ffffff", "#257de0"]), "flagged", (-1, 1)),
                  (np.where(y[i] < 0, -1, (y[i] == 1) & ~flagged), fire_map, "missed fire", (-1, 1)),
                  (np.log10(1 + pop[i]), "Greys", "population (log10 1+people/km²)", (0, 3)))
        for ax, (img, cmap, title, (lo, hi)) in zip(axes[i], panels):
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True), spine.set_color(GRID)
            if i == 0:
                ax.set_title(title, fontsize=7)
        axes[i, 0].set_ylabel(f"{r.reason}\n{r.missed_share:.0%} missed", fontsize=7)
        axes[i, 3].contour(populated(pop[i]), levels=[0.5], colors="#ec4647", linewidths=0.6)
    fig.suptitle(f"Example test crops, {MODEL_NAMES[model]} seed 0, WISER capped α = {alpha:.0%} "
                 "(not flagged is not an all-clear; red outline = populated)", fontsize=8)
    _save(fig, "examples.png")


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    all_figures()
