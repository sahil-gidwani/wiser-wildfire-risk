"""Run experiments 2-4 (docs/evaluation.md), using saved scores only.

For every model in outputs/scores/ (and "flag everything"), every rule picks its cutoff on one set
of crops and is measured on another:

- official: cutoffs from the calibration crops, measured on the test crops, with a bootstrap over
  test crops (validity check 2, experiments 3 and 4);
- swapped: cutoffs from the test crops, measured on the calibration crops (validity check 2);
- resplit: the calibration and test crops pooled, then RESPLITS random splits for each calibration
  size (validity check 1, seed 0 of CHECK_MODELS). Mean realised miss rate, with its simulation error.

The settings were locked before the test crops were used (decision 26). Changing them now makes
the results exploratory.

Output: outputs/results.csv   one row per (model, seed, rule, alpha, check, calibration size, metric)
        outputs/summary.csv   the main table: mean and spread over seeds
        outputs/examples.csv  the four example crops of experiment 4
        outputs/figures/      the figures (wiser.figures)
Run: python -m wiser.evaluate
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wiser.calibrate import FIXED_CUTOFF, cutoff_from_pixels, pooled_quantile
from wiser.data import FIRE_TODAY, POPULATION, distance_to_fire, load, new_fire, populated, stored_crops
from wiser.metrics import CAP, auroc, average_precision, crop_weights
from wiser.train import SCORES_DIR

OUT = Path("outputs")
ALPHAS = (0.05, 0.10)
ALPHA_GRID = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)  # WISER capped only, for the plot of flagged area against alpha
POP_SHARE = 0.5  # alpha_pop = POP_SHARE * alpha: 5 % at alpha = 10 % (decision 26)
CHECK_MODELS = ("trees", "unet", "buffer_tile")  # validity check 1 runs on seed 0 of these
RESPLITS = 1000
CAL_SIZES = (100, 200, 400, 800)  # plus half of the pooled crops
BOOTSTRAP = 1000
SEED = 0

RULES = {  # rule -> the miss rate it promises to keep at alpha (None: no promise)
    "fixed cutoff 0": None,
    "pixel-pooled (Dayan 2026)": "missed_pooled",
    "per-crop CRC": "missed_per_crop",
    "WISER pooled": "missed_pooled",
    "WISER capped": "missed_capped",
    "WISER + populated cutoff": "missed_populated_per_crop",  # and missed_rest_capped <= alpha
    "WISER capped + flag populated": None,  # the trivial way to never miss a populated cell
}
KIND = {"per-crop CRC": "per_crop", "WISER pooled": "pooled", "WISER capped": "capped"}
DISTANCE_BANDS = ("0km", "1km", "2-3km", ">3km")  # distance on the whole tile to today's nearest fire
DISTANCE_EDGES = (0.5, 1.5, 3.5)  # pixel distances are 0, 1, 1.41, 2, 2.24, ... km
DENSITY_CLASSES = ("0", "0-10", "10-100", ">100")  # people per km² (GPWv4)


def main():
    inputs, labels, tiles = load()
    parts = {role: crop_set(inputs, labels, tiles[tiles.role == role]) for role in ("calibration", "test")}
    runs = score_folders()
    rng = np.random.default_rng(SEED)
    boot = rng.multinomial(parts["test"]["n"], np.full(parts["test"]["n"], 1 / parts["test"]["n"]), size=BOOTSTRAP)

    rows, examples = [], {}
    for model, seed, scores in [("everything", 0, None)] + runs:
        for role, part in parts.items():
            part["s"] = np.zeros(part["y"].shape) if scores is None else scores[part["tile_id"]].astype(np.float64)
            set_fire_scores(part)
        cal, test = parts["calibration"], parts["test"]
        rows += official(model, seed, cal, test, boot)
        rows += official(model, seed, test, cal, None, check="swapped")
        if scores is not None:
            rows += [row(model, seed, "-", np.nan, "official", m, f(test["s"], test["y"]))
                     for m, f in (("ap", average_precision), ("auroc", auroc))]
        if seed == 0 and model in ("unet", "buffer_tile", "trees"):
            examples[model] = per_crop_view(test, calibrate("WISER capped", cal, 0.10))
        print(f"done: {model} seed {seed}", flush=True)

    rows += resplits(runs, parts)
    table = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "results.csv", index=False)
    summary = summarise(table)
    summary.to_csv(OUT / "summary.csv", index=False)
    chosen = pick_examples(examples, parts["test"])
    chosen.to_csv(OUT / "examples.csv", index=False)
    print(summary.to_string(index=False))
    print(chosen.to_string(index=False))

    from wiser.figures import all_figures

    all_figures(table, chosen)


# ---- Crops and their fire pixels ----

def crop_set(inputs, labels, sub):
    """Everything about a set of stored crops that the measurements need, except the scores."""
    today_tiles = np.stack([inputs[t, FIRE_TODAY] for t in sub.tile_id])
    distance = stored_crops(distance_to_fire(today_tiles), sub.assign(tile_id=np.arange(len(sub))))
    y = stored_crops(labels, sub)
    pop = stored_crops(inputs[:, POPULATION], sub)
    today = stored_crops(inputs[:, FIRE_TODAY], sub)
    fire = y == 1
    return {
        "tile_id": sub.tile_id.to_numpy(), "n": len(sub), "y": y, "valid": y >= 0,
        "pop": populated(pop), "density": np.digitize(pop, (1e-9, 10.0, 100.0)),  # 0, (0, 10), [10, 100], > 100
        "fire_crop": np.nonzero(fire)[0], "fire_pop": populated(pop[fire]), "fire_new": new_fire(y, today)[fire],
        "fire_band": np.digitize(distance[fire], DISTANCE_EDGES), "fire_density": np.digitize(pop[fire], (1e-9, 10.0, 100.0)),
    }


def set_fire_scores(part):
    part["fire_s"] = part["s"][part["y"] == 1]


def score_folders():
    """(model, seed, scores aligned with the tiles table) for every saved model."""
    _, _, tiles = load()
    runs = []
    for folder in sorted(p for p in SCORES_DIR.glob("*") if (p / "scores.npy").exists()):
        meta = json.loads((folder / "meta.json").read_text())
        scores, ids = np.load(folder / "scores.npy"), np.load(folder / "tile_ids.npy")
        aligned = np.full((tiles.tile_id.max() + 1,) + scores.shape[1:], np.nan, np.float32)
        aligned[ids] = scores
        runs.append((meta["model"], meta["seed"], aligned))
    return runs


# ---- Rules ----

def calibrate(rule, part, alpha):
    """The cutoffs (for populated pixels, for all other pixels) a rule picks on a set of crops."""
    s, crop, pop, n = part["fire_s"], part["fire_crop"], part["fire_pop"], part["n"]
    if rule == "fixed cutoff 0":
        t = FIXED_CUTOFF
    elif rule == "pixel-pooled (Dayan 2026)":
        t = pooled_quantile(s, alpha)
    elif rule in KIND:
        t = cutoff_from_pixels(s, crop, n, alpha, KIND[rule])
    elif rule == "WISER + populated cutoff":
        return (cutoff_from_pixels(s[pop], crop[pop], n, POP_SHARE * alpha, "per_crop"),
                cutoff_from_pixels(s[~pop], crop[~pop], n, alpha, "capped"))
    elif rule == "WISER capped + flag populated":
        return -np.inf, cutoff_from_pixels(s, crop, n, alpha, "capped")
    else:
        raise ValueError(rule)
    return t, t


def missed_fire(part, cut):
    """Which fire pixels of a set of crops a pair of cutoffs leaves unflagged."""
    return part["fire_s"] < np.where(part["fire_pop"], cut[0], cut[1])


# ---- Measuring ----

def ratio(num, den, boot):
    """sum(num) / sum(den) over crops, and the same for each bootstrap resample (rows of `boot`)."""
    value = float(num.sum() / den.sum()) if den.sum() > 0 else np.nan
    if boot is None:
        return value, None
    with np.errstate(invalid="ignore", divide="ignore"):
        return value, (boot @ num) / (boot @ den)


def rate(crop, missed, n, kind, boot=None):
    """A miss rate over crops from per-pixel facts: the crop of each counted fire pixel, and if it was missed."""
    P = np.bincount(crop, minlength=n)
    FN = np.bincount(crop[missed], minlength=n)
    w = crop_weights(P, kind, CAP)
    rho = np.divide(FN, P, out=np.zeros(n), where=P > 0)
    return ratio(w * rho, w, boot)


def miss_rates(part, cut, boot=None, full=True):
    """Realised miss rates of a pair of cutoffs on a set of crops."""
    crop, pop, n = part["fire_crop"], part["fire_pop"], part["n"]
    missed = missed_fire(part, cut)
    out = {f"missed_{k}": rate(crop, missed, n, k, boot) for k in ("per_crop", "pooled", "capped")}
    out["missed_populated_per_crop"] = rate(crop[pop], missed[pop], n, "per_crop", boot)
    out["missed_rest_capped"] = rate(crop[~pop], missed[~pop], n, "capped", boot)
    if not full:
        return out
    new = part["fire_new"]
    out["missed_new_fire"] = rate(crop[new], missed[new], n, "pooled", boot)
    out["missed_continuing_fire"] = rate(crop[~new], missed[~new], n, "pooled", boot)
    all_misses = np.bincount(crop[missed], minlength=n).astype(np.float64)
    for k, band in enumerate(DISTANCE_BANDS):
        b = part["fire_band"] == k
        out[f"missed_distance_{band}"] = rate(crop[b], missed[b], n, "pooled", boot)
        out[f"miss_share_distance_{band}"] = ratio(np.bincount(crop[b & missed], minlength=n), all_misses, boot)
        out[f"fire_share_distance_{band}"] = ratio(np.bincount(crop[b], minlength=n), np.bincount(crop, minlength=n), boot)
    for k, cls in enumerate(DENSITY_CLASSES):
        d = part["fire_density"] == k
        out[f"missed_density_{cls}"] = rate(crop[d], missed[d], n, "pooled", boot)
    return out


def areas(part, cut, boot=None):
    """Flagged share of valid pixels: overall, in populated pixels and by density class."""
    flagged = np.where(part["pop"], part["s"] >= cut[0], part["s"] >= cut[1]) & part["valid"]
    per_crop = lambda m: m.sum(axis=(1, 2)).astype(np.float64)
    out = {"flagged_area": ratio(per_crop(flagged), per_crop(part["valid"]), boot),
           "flagged_area_populated": ratio(per_crop(flagged & part["pop"]), per_crop(part["valid"] & part["pop"]), boot)}
    for k, cls in enumerate(DENSITY_CLASSES):
        d = part["density"] == k
        out[f"flagged_area_density_{cls}"] = ratio(per_crop(flagged & d), per_crop(part["valid"] & d), boot)
    return out


def row(model, seed, rule, alpha, check, metric, value, boot=None, cal_size=np.nan, low=np.nan, high=np.nan):
    if boot is not None and np.isfinite(boot).any():
        low, high = np.nanpercentile(boot, [2.5, 97.5])
    return {"model": model, "seed": seed, "rule": rule, "alpha": alpha, "check": check, "cal_size": cal_size,
            "metric": metric, "value": value, "low": low, "high": high}


def official(model, seed, cal, test, boot, check="official"):
    """Every rule at every alpha: calibrate on `cal`, measure on `test`."""
    rows = []
    for rule in RULES:
        alphas = sorted(set(ALPHAS) | set(ALPHA_GRID)) if rule == "WISER capped" else ALPHAS
        for alpha in ([np.nan] if rule == "fixed cutoff 0" else alphas):
            cut = calibrate(rule, cal, alpha)
            rows += [row(model, seed, rule, alpha, check, "cutoff_populated", cut[0]),
                     row(model, seed, rule, alpha, check, "cutoff", cut[1])]
            if model.startswith("buffer"):  # a cutoff of -r flags everything within r km of today's fire
                rows.append(row(model, seed, rule, alpha, check, "radius_km", -cut[1]))
            measured = {**miss_rates(test, cut, boot), **areas(test, cut, boot)}
            rows += [row(model, seed, rule, alpha, check, m, v, b) for m, (v, b) in measured.items()]
    return rows


# ---- Validity check 1: random re-splits ----

def resplits(runs, parts):
    """Validity check 1 on seed 0 of CHECK_MODELS, in parallel processes."""
    pooled = {}
    for model, seed, scores in runs:
        if seed != 0 or model not in CHECK_MODELS:
            continue
        cal, test = parts["calibration"], parts["test"]
        pooled[model] = {
            "n": cal["n"] + test["n"],
            "fire_s": np.concatenate([scores[cal["tile_id"]][cal["y"] == 1], scores[test["tile_id"]][test["y"] == 1]]).astype(np.float64),
            "fire_crop": np.concatenate([cal["fire_crop"], test["fire_crop"] + cal["n"]]),
            "fire_pop": np.concatenate([cal["fire_pop"], test["fire_pop"]]),
        }
    tasks = [(model, p, size, SEED + 1 + i, RESPLITS) for model, p in pooled.items()
             for i, size in enumerate(sorted({s for s in CAL_SIZES if s < p["n"] // 2} | {p["n"] // 2}))]
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks) or 1)) as pool:
        for done in pool.map(resplit_task, tasks):
            rows += done
    return rows


def resplit_task(task):
    """RESPLITS random splits of the pooled crops: calibrate on `size` crops, measure on the rest."""
    model, p, size, seed, n_splits = task
    rng = np.random.default_rng(seed)
    order = np.argsort(p["fire_s"], kind="stable")  # sorted once, so every subset is already sorted
    p = {k: (v[order] if k.startswith("fire") else v) for k, v in p.items()}
    results = {}
    for _ in range(n_splits):
        is_cal = np.zeros(p["n"], bool)
        is_cal[rng.choice(p["n"], size, replace=False)] = True
        sel = is_cal[p["fire_crop"]]
        new_id = np.cumsum(is_cal) - 1
        cal = {"n": size, "fire_s": p["fire_s"][sel], "fire_crop": new_id[p["fire_crop"][sel]], "fire_pop": p["fire_pop"][sel]}
        rest = {"n": p["n"], "fire_s": p["fire_s"][~sel], "fire_crop": p["fire_crop"][~sel], "fire_pop": p["fire_pop"][~sel]}
        for rule, target in RULES.items():
            if target is None:
                continue
            for alpha in ALPHAS:
                measured = miss_rates(rest, calibrate(rule, cal, alpha), full=False)
                for metric, (value, _) in measured.items():
                    results.setdefault((rule, alpha, metric), []).append(value)
    rows = []
    for (rule, alpha, metric), values in results.items():
        v = np.asarray(values)
        mean, se = np.nanmean(v), np.nanstd(v) / np.sqrt(np.isfinite(v).sum())
        rows.append(row(model, 0, rule, alpha, "resplit", metric, mean, cal_size=size, low=mean - 1.96 * se, high=mean + 1.96 * se))
    print(f"re-splits done: {model}, {size} calibration crops", flush=True)
    return rows


# ---- Summary and example crops ----

SUMMARY_METRICS = ("missed_capped", "missed_per_crop", "missed_new_fire", "flagged_area", "radius_km")


def summarise(table):
    """Main table: WISER capped (and the other rules) on the official split, mean and spread over seeds."""
    t = table[(table.check == "official") & (table.metric.isin(SUMMARY_METRICS + ("ap",)))]
    ap = t[t.metric == "ap"].groupby("model").value.agg(["mean", "std"]).rename(columns={"mean": "ap", "std": "ap_spread"})
    t = t[t.alpha.isin(ALPHAS)]
    g = t.groupby(["model", "rule", "alpha", "metric"]).value
    seeds = t.groupby(["model", "rule", "alpha"]).seed.nunique().rename("seeds")
    out = g.mean().unstack("metric").join(g.std().unstack("metric").add_suffix("_spread")).join(seeds)
    return out.reset_index().merge(ap, left_on="model", right_index=True, how="left")


def per_crop_view(part, cut):
    """Per test crop: its share of fire missed and its flagged share, under a pair of cutoffs."""
    missed = missed_fire(part, cut)
    P = np.bincount(part["fire_crop"], minlength=part["n"])
    FN = np.bincount(part["fire_crop"][missed], minlength=part["n"])
    flagged = (part["s"] >= cut[1]) & part["valid"]
    return {"P": P, "rho": np.divide(FN, P, out=np.full(part["n"], np.nan), where=P > 0),
            "area": flagged.sum(axis=(1, 2)) / np.maximum(part["valid"].sum(axis=(1, 2)), 1)}


def pick_examples(views, test):
    """The four example crops of experiment 4, by the rule fixed in advance (U-Net seed 0, WISER capped, 10 %)."""
    main = views.get("unet") or next(iter(views.values()))
    rho = main["rho"]
    fire = np.flatnonzero(main["P"] > 0)

    def closest(q):
        return fire[np.argmin(np.abs(rho[fire] - np.quantile(rho[fire], q)))]  # ties: the lowest tile_id

    pop_fire = np.bincount(test["fire_crop"][test["fire_pop"]], minlength=test["n"])
    picks = [("median-miss crop", closest(0.5)), ("90th-percentile failure", closest(0.9)),
             ("most populated fire", int(np.argmax(pop_fire)))]
    if "unet" in views and "buffer_tile" in views:
        gap = np.abs(views["unet"]["area"] - views["buffer_tile"]["area"])
        picks.append(("largest U-Net vs buffer gap in flagged area", int(fire[np.argmax(gap[fire])])))
    return pd.DataFrame([{"reason": r, "tile_id": int(test["tile_id"][i]), "fire_pixels": int(main["P"][i]),
                          "missed_share": float(rho[i]), "flagged_share": float(main["area"][i])} for r, i in picks])


if __name__ == "__main__":
    main()
