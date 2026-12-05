"""Build the demo: a static HTML gallery of test crops.

For each crop it shows observed fire, flagged area, missed fire and population, under WISER and
the baselines (standard per-crop CRC and the pixel-pooled rule), for each main model and the
whole-tile buffer. You can filter by distance band, density class and fire size. It reads only
saved outputs (scores, cutoffs in results.csv, the example crops) and writes one self-contained file.

Output: outputs/demo/index.html
Run: python -m wiser.demo
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wiser.data import FIRE_TODAY, POPULATION, distance_to_fire, load, populated, stored_crops
from wiser.evaluate import DENSITY_CLASSES, DISTANCE_BANDS, DISTANCE_EDGES, OUT, POP_SHARE
from wiser.train import SCORES_DIR

DEMO = OUT / "demo" / "index.html"
MODELS = {"unet": "Tiny U-Net", "trees": "Gradient-boosted trees", "buffer_tile": "Distance buffer (whole tile)"}
RULES = ("WISER capped", "per-crop CRC", "pixel-pooled (Dayan 2026)", "WISER + populated cutoff")
ALPHAS = (0.05, 0.10)
CROPS_PER_SIZE = 40  # test crops shown per fire-size class, drawn at random (seed 0), plus the examples
SIZES = (("small", 1, 31), ("medium", 32, 255), ("large", 256, 1024))  # fire pixels in the crop
SEED = 0


def main():
    inputs, labels, tiles = load()
    results = pd.read_csv(OUT / "results.csv")
    examples = pd.read_csv(OUT / "examples.csv") if (OUT / "examples.csv").exists() else pd.DataFrame(columns=["tile_id", "reason"])
    test = tiles[(tiles.role == "test") & (tiles.fire_tomorrow > 0)]
    chosen = pick_crops(test, examples)
    sub = test.set_index("tile_id").loc[chosen].reset_index()

    y = stored_crops(labels, sub)
    pop = stored_crops(inputs[:, POPULATION], sub)
    today = stored_crops(inputs[:, FIRE_TODAY], sub)
    whole = np.stack([inputs[t, FIRE_TODAY] for t in sub.tile_id])
    distance = stored_crops(distance_to_fire(whole), sub.assign(tile_id=np.arange(len(sub))))
    reasons = dict(zip(examples.tile_id, examples.reason))

    models = {m: name for m, name in MODELS.items() if (SCORES_DIR / f"{m}_seed0" / "scores.npy").exists()}
    scores = {}
    for m in models:
        ids = np.load(SCORES_DIR / f"{m}_seed0" / "tile_ids.npy")
        row_of = {t: i for i, t in enumerate(ids)}
        s = np.load(SCORES_DIR / f"{m}_seed0" / "scores.npy", mmap_mode="r")
        scores[m] = np.stack([s[row_of[t]] for t in sub.tile_id])

    crops = []
    for i, t in enumerate(sub.tile_id):
        fire = y[i] == 1
        n_fire = int(fire.sum())
        crops.append({
            "id": int(t), "reason": reasons.get(t, ""), "fire": n_fire,
            "size": next(name for name, lo, hi in SIZES if lo <= n_fire <= hi),
            "band": DISTANCE_BANDS[int(np.digitize(np.median(distance[i][fire]), DISTANCE_EDGES))],
            "density": DENSITY_CLASSES[int(np.digitize(pop[i][fire].max(), (1e-9, 10.0, 100.0)))],
            "y": "".join("u01"[v + 1] for v in y[i].ravel()),
            "today": "".join("1" if v == 1 else "0" for v in today[i].ravel()),
            "pop": "".join(str(min(int(np.log10(1 + v)), 3)) for v in pop[i].ravel()),
            "populated": "".join("1" if v else "0" for v in populated(pop[i]).ravel()),
            "s": {m: np.round(scores[m][i].astype(np.float64), 2).ravel().tolist() for m in models},
        })

    data = {"models": models, "rules": RULES, "alphas": ALPHAS, "popShare": POP_SHARE,
            "cutoffs": cutoffs(results, models), "summary": summary(results, models), "crops": crops,
            "bands": DISTANCE_BANDS, "densities": DENSITY_CLASSES, "sizes": [s[0] for s in SIZES]}
    DEMO.parent.mkdir(parents=True, exist_ok=True)
    DEMO.write_text(PAGE.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    print(f"demo with {len(crops)} test crops saved to {DEMO}")


def pick_crops(test, examples):
    """The example crops, then up to CROPS_PER_SIZE random test crops of each fire size."""
    rng = np.random.default_rng(SEED)
    chosen = [int(t) for t in examples.tile_id if t in set(test.tile_id)]
    for _, lo, hi in SIZES:
        pool = test[test.fire_tomorrow.between(lo, hi) & ~test.tile_id.isin(chosen)].tile_id.to_numpy()
        chosen += rng.choice(pool, min(CROPS_PER_SIZE, len(pool)), replace=False).tolist()
    return chosen


def official(results, models):
    return results[(results.check == "official") & (results.seed == 0) & results.model.isin(list(models))
                   & results.rule.isin(RULES) & results.alpha.round(4).isin(ALPHAS)]


def cutoffs(results, models):
    """model -> rule -> alpha -> [cutoff for populated pixels, cutoff for the others], picked on calibration crops."""
    out = {}
    for r in official(results, models)[lambda t: t.metric.isin(["cutoff", "cutoff_populated"])].itertuples():
        pair = out.setdefault(r.model, {}).setdefault(r.rule, {}).setdefault(f"{r.alpha:.2f}", [None, None])
        value = r.value if np.isfinite(r.value) else ("-inf" if r.value < 0 else "inf")  # JSON has no infinity
        pair[0 if r.metric == "cutoff_populated" else 1] = value
    return out


def summary(results, models):
    """model -> rule -> alpha -> realised miss rates and flagged area on all test crops (seed 0)."""
    keep = ("missed_capped", "missed_per_crop", "missed_pooled", "missed_populated_per_crop", "flagged_area")
    out = {}
    for r in official(results, models)[lambda t: t.metric.isin(keep)].itertuples():
        out.setdefault(r.model, {}).setdefault(r.rule, {}).setdefault(f"{r.alpha:.2f}", {})[r.metric] = [r.value, r.low, r.high]
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WISER: risk-controlled next-day fire maps on NDWS test crops</title>
<style>
  :root { color-scheme: light; --surface: #ffffff; --surface-2: #f5f5f4; --text: #191919; --muted: #666666;
          --line: #e5e5e5; --fire: #ec4647; --flag: #257de0; --unknown: #d0d0d0; }
  @media (prefers-color-scheme: dark) {
    :root { color-scheme: dark; --surface: #191919; --surface-2: #232323; --text: #efefef; --muted: #9c9c9c;
            --line: #333333; --fire: #eb6263; --flag: #338ced; --unknown: #555555; }
  }
  body { margin: 0; font: 14px/1.45 system-ui, sans-serif; background: var(--surface); color: var(--text); }
  header, main { max-width: 1180px; margin: 0 auto; padding: 16px 20px; }
  h1 { font-size: 20px; margin: 0 0 6px; }
  p { margin: 6px 0; color: var(--muted); max-width: 880px; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: end; padding: 12px 0; border-bottom: 1px solid var(--line);
              position: sticky; top: 0; background: var(--surface); z-index: 2; }
  label { display: flex; flex-direction: column; font-size: 12px; color: var(--muted); gap: 3px; }
  select { font: inherit; padding: 4px 6px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface-2); color: var(--text); }
  .stats { display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0; }
  .stat { background: var(--surface-2); border-radius: 8px; padding: 8px 12px; min-width: 150px; }
  .stat b { display: block; font-size: 20px; font-variant-numeric: tabular-nums; }
  .stat span { font-size: 12px; color: var(--muted); }
  .legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin: 8px 0; flex-wrap: wrap; }
  .sw { display: inline-block; width: 11px; height: 11px; border-radius: 2px; vertical-align: -1px; margin-right: 4px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(540px, 1fr)); gap: 14px; }
  .crop { border: 1px solid var(--line); border-radius: 8px; padding: 10px; }
  .crop h3 { margin: 0 0 6px; font-size: 13px; font-weight: 600; }
  .crop .meta { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .panels { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .panels figure { margin: 0; }
  .panels figcaption { font-size: 11px; color: var(--muted); text-align: center; }
  canvas { width: 100%; image-rendering: pixelated; border-radius: 3px; background: var(--surface-2); }
  .empty { color: var(--muted); padding: 24px 0; }
</style>
</head>
<body>
<header>
  <h1>Risk-controlled next-day fire maps on NDWS test crops</h1>
  <p>A retrospective benchmark on the Next Day Wildfire Spread dataset (NDWS, 1 km pixels, 32 × 32 km crops).
     For a target α, WISER capped keeps the expected capped miss rate of MODIS-detected next-day fire pixels
     at most α, for crops like the calibration crops (NDWS crops from the official eval split). This follows
     directly from the conformal risk control theorem (Angelopoulos et al. 2024). It is a promise on average
     over crops, not for any single crop, and not for fire the satellite did not detect.</p>
  <p>A pixel that is not flagged is not an all-clear. Population is GPWv4 density at 1 km, a census proxy,
     not people at risk. The cutoffs were picked on calibration crops; everything shown is on test crops.</p>
</header>
<main>
  <div class="controls">
    <label>Model <select id="model"></select></label>
    <label>Rule <select id="rule"></select></label>
    <label>Target α <select id="alpha"></select></label>
    <label>Distance from today's fire <select id="band"><option value="">all</option></select></label>
    <label>Population density (people/km²) <select id="density"><option value="">all</option></select></label>
    <label>Fire size <select id="size"><option value="">all</option></select></label>
  </div>
  <div class="stats" id="stats"></div>
  <div class="legend">
    <span><i class="sw" style="background:var(--fire)"></i>fire tomorrow (observed) / missed fire</span>
    <span><i class="sw" style="background:var(--flag)"></i>flagged</span>
    <span><i class="sw" style="background:var(--unknown)"></i>unknown pixel</span>
    <span>outline: burning today · population panel: darker = denser, red outline = populated (≥ 10 people/km²)</span>
  </div>
  <div class="grid" id="grid"></div>
</main>
<script>
const DATA = /*DATA*/null;
const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = v => (v === undefined || v === null || isNaN(v)) ? "–" : (100 * v).toFixed(1) + " %";

function fill(select, values, labels) {
  for (const [i, v] of values.entries()) select.add(new Option(labels ? labels[i] : v, v));
}
fill($("model"), Object.keys(DATA.models), Object.values(DATA.models));
fill($("rule"), DATA.rules);
fill($("alpha"), DATA.alphas.map(a => a.toFixed(2)), DATA.alphas.map(a => (100 * a).toFixed(0) + " %"));
$("alpha").value = "0.10";
fill($("band"), DATA.bands, DATA.bands.map(b => b.replace("km", " km")));
fill($("density"), DATA.densities);
fill($("size"), DATA.sizes, ["small (< 32 fire pixels)", "medium (32–255)", "large (≥ 256)"]);
for (const id of ["model", "rule", "alpha", "band", "density", "size"]) $(id).addEventListener("change", render);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);

const num = v => v === "-inf" ? -Infinity : v === "inf" ? Infinity : v;

function draw(canvas, colourOf, outline) {
  const n = 32, scale = 4;
  canvas.width = canvas.height = n * scale;
  const ctx = canvas.getContext("2d");
  for (let k = 0; k < n * n; k++) {
    const c = colourOf(k);
    if (!c) continue;
    ctx.fillStyle = c;
    ctx.fillRect((k % n) * scale, Math.floor(k / n) * scale, scale, scale);
  }
  if (outline) {
    ctx.strokeStyle = outline.colour; ctx.lineWidth = 1;
    for (let k = 0; k < n * n; k++) {
      if (outline.mask[k] !== "1") continue;
      const x = (k % n) * scale, y = Math.floor(k / n) * scale;
      if (k % n === n - 1 || outline.mask[k + 1] !== "1") line(ctx, x + scale, y, x + scale, y + scale);
      if (k % n === 0 || outline.mask[k - 1] !== "1") line(ctx, x, y, x, y + scale);
      if (k < n || outline.mask[k - n] !== "1") line(ctx, x, y, x + scale, y);
      if (k >= n * (n - 1) || outline.mask[k + n] !== "1") line(ctx, x, y + scale, x + scale, y + scale);
    }
  }
}
function line(ctx, a, b, c, d) { ctx.beginPath(); ctx.moveTo(a + .5, b + .5); ctx.lineTo(c + .5, d + .5); ctx.stroke(); }

function render() {
  const model = $("model").value, rule = $("rule").value, alpha = $("alpha").value;
  const [tPop, tRest] = DATA.cutoffs[model][rule][alpha].map(num);
  const s = DATA.summary[model]?.[rule]?.[alpha] ?? {};
  const target = rule === "WISER + populated cutoff" ? "missed_populated_per_crop" : rule === "per-crop CRC" ? "missed_per_crop"
               : rule.startsWith("pixel") ? "missed_pooled" : "missed_capped";
  const targetName = {missed_capped: "capped", missed_per_crop: "per-crop", missed_pooled: "pooled",
                      missed_populated_per_crop: "per-crop, populated pixels"}[target];
  const promised = rule === "WISER + populated cutoff" ? DATA.popShare * alpha : +alpha;
  $("stats").innerHTML =
    `<div class="stat"><span>missed on all test crops (${targetName})</span><b>${pct(s[target]?.[0])}</b><span>target ${pct(promised)}${rule.startsWith("pixel") ? ", no guarantee" : ""}</span></div>` +
    `<div class="stat"><span>missed (capped)</span><b>${pct(s.missed_capped?.[0])}</b><span>95 % bootstrap ${pct(s.missed_capped?.[1])} – ${pct(s.missed_capped?.[2])}</span></div>` +
    `<div class="stat"><span>flagged share of the land</span><b>${pct(s.flagged_area?.[0])}</b><span>95 % bootstrap ${pct(s.flagged_area?.[1])} – ${pct(s.flagged_area?.[2])}</span></div>`;

  const fire = css("--fire"), flag = css("--flag"), unknown = css("--unknown"), text = css("--text");
  const shown = DATA.crops.filter(c => (!$("band").value || c.band === $("band").value)
    && (!$("density").value || c.density === $("density").value) && (!$("size").value || c.size === $("size").value));
  const grid = $("grid");
  grid.innerHTML = shown.length ? "" : '<div class="empty">No crops match these filters.</div>';
  for (const c of shown) {
    const sc = c.s[model];
    const flagged = k => sc[k] >= (c.populated[k] === "1" ? tPop : tRest);
    let P = 0, FN = 0, valid = 0, F = 0;
    for (let k = 0; k < 1024; k++) {
      if (c.y[k] === "u") continue;
      valid++; if (flagged(k)) F++;
      if (c.y[k] === "1") { P++; if (!flagged(k)) FN++; }
    }
    const div = document.createElement("div");
    div.className = "crop";
    div.innerHTML = `<h3>Test tile ${c.id}${c.reason ? " · " + c.reason : ""}</h3>
      <div class="meta">${c.fire} fire pixels · distance band ${c.band.replace("km", " km")} · density ${c.density} ·
      missed here ${(100 * FN / P).toFixed(0)} % · flagged here ${(100 * F / valid).toFixed(0)} %</div>
      <div class="panels"><figure><canvas></canvas><figcaption>observed fire tomorrow</figcaption></figure>
      <figure><canvas></canvas><figcaption>flagged</figcaption></figure>
      <figure><canvas></canvas><figcaption>missed fire</figcaption></figure>
      <figure><canvas></canvas><figcaption>population</figcaption></figure></div>`;
    const [a, b, m, p] = div.querySelectorAll("canvas");
    const today = {mask: c.today, colour: text};
    draw(a, k => c.y[k] === "u" ? unknown : c.y[k] === "1" ? fire : null, today);
    draw(b, k => c.y[k] === "u" ? unknown : flagged(k) ? flag : null, today);
    draw(m, k => c.y[k] === "u" ? unknown : (c.y[k] === "1" && !flagged(k)) ? fire : null, today);
    const greys = ["rgba(128,128,128,0)", "rgba(128,128,128,.35)", "rgba(128,128,128,.65)", "rgba(128,128,128,1)"];
    draw(p, k => greys[+c.pop[k]], {mask: c.populated, colour: fire});
    grid.appendChild(div);
  }
}
render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
