"""End-to-end check of the experiments on a small fake dataset, in a temporary folder.

Run: python -m pytest
"""
import json

import numpy as np
import pandas as pd
import pytest

from wiser import evaluate
from wiser.data import FIRE_TODAY, INPUTS, POPULATION, TILE
from wiser.models import buffer_tile


def fake_outputs(n=360, seed=0):
    """Fake converted data and three models' saved scores under outputs/."""
    rng = np.random.default_rng(seed)
    inputs = np.zeros((n, len(INPUTS), TILE, TILE), np.float32)
    labels = np.zeros((n, TILE, TILE), np.int8)
    yy, xx = np.mgrid[:TILE, :TILE]
    for i in range(n):
        cy, cx = rng.integers(16, 48, size=2)
        r = rng.uniform(1, 6)
        d = np.hypot(yy - cy, xx - cx)
        inputs[i, FIRE_TODAY] = d < r
        labels[i] = (d < r + rng.uniform(0, 4)) & (rng.random((TILE, TILE)) < 0.8)
        labels[i, :2] = -1  # a strip of unknown pixels
        inputs[i, POPULATION] = rng.choice([0, 5, 50, 500], size=(TILE, TILE), p=[0.4, 0.3, 0.2, 0.1])
    roles = np.array(["train"] * 60 + ["validation"] * 60 + ["calibration"] * 120 + ["test"] * 120)
    tiles = pd.DataFrame({"tile_id": np.arange(n), "role": roles, "is_copy": False,
                          "crop_row": rng.integers(0, 33, n), "crop_col": rng.integers(0, 33, n)})
    from wiser.data import stored_crops

    tiles["fire_tomorrow"] = (stored_crops(labels, tiles) == 1).sum(axis=(1, 2))
    data = evaluate.OUT / "data"
    data.mkdir(parents=True)
    np.save(data / "inputs.npy", inputs)
    np.save(data / "labels.npy", labels)
    tiles.to_csv(data / "tiles.csv", index=False)

    scored = tiles[tiles.role != "train"]
    base = buffer_tile(inputs[scored.tile_id, FIRE_TODAY], scored.crop_row.to_numpy(), scored.crop_col.to_numpy())
    for model, noise in (("buffer_tile", 0.0), ("unet", 1.0), ("trees", 2.0)):
        out = evaluate.SCORES_DIR / f"{model}_seed0"
        out.mkdir(parents=True)
        np.save(out / "scores.npy", (base + noise * rng.normal(size=base.shape)).astype(np.float32))
        np.save(out / "tile_ids.npy", scored.tile_id.to_numpy())
        (out / "meta.json").write_text(json.dumps({"model": model, "seed": 0}))


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "RESPLITS", 40)
    monkeypatch.setattr(evaluate, "BOOTSTRAP", 50)
    monkeypatch.setattr(evaluate, "CAL_SIZES", (40,))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    fake_outputs()
    evaluate.main()
    return pd.read_csv(evaluate.OUT / "results.csv")


def test_everything_is_written(results):
    for name in ("summary.csv", "examples.csv", "figures/validity.png", "figures/cost.png",
                 "figures/misses.png", "figures/exposure.png", "figures/examples.png"):
        assert (evaluate.OUT / name).exists(), name
    assert set(results.check) == {"official", "swapped", "resplit"}
    assert len(pd.read_csv(evaluate.OUT / "examples.csv")) == 4


def test_flag_everything_misses_nothing(results):
    t = results[(results.model == "everything") & (results.check == "official")]
    assert np.allclose(t[t.metric == "flagged_area"].value, 1)
    assert np.allclose(t[t.metric == "missed_capped"].value, 0)


def test_measured_numbers_make_sense(results):
    t = results[results.check == "official"]
    shares = t[t.metric.str.startswith(("missed_", "flagged_area", "miss_share", "fire_share"))].value.dropna()
    assert shares.between(0, 1).all()
    # A stricter target never flags less land.
    area = t[(t.rule == "WISER capped") & (t.metric == "flagged_area")].groupby(["model", "alpha"]).value.mean()
    for model in ("unet", "trees", "buffer_tile"):
        assert area[model].is_monotonic_decreasing
    # Distance bands split all the fire and all the misses.
    one = t[(t.model == "unet") & (t.rule == "WISER capped") & (t.alpha == 0.1)].set_index("metric").value
    assert one.filter(like="fire_share_distance").sum() == pytest.approx(1)
    assert one.filter(like="miss_share_distance").sum() == pytest.approx(1)
    # The populated cutoff is at most the other one: it flags at least as much where people are.
    two = t[(t.rule == "WISER + populated cutoff")].pivot_table(index=["model", "alpha"], columns="metric", values="value")
    assert (two.cutoff_populated <= two.cutoff + 1e-9).all() or two.cutoff_populated.isna().all()


def test_resplit_rows_have_intervals(results):
    t = results[results.check == "resplit"]
    assert set(t.model) == {"unet", "trees", "buffer_tile"}
    assert (t.low <= t.value).all() and (t.value <= t.high).all()


def test_demo_is_built(results):
    from wiser import demo

    demo.main()
    page = demo.DEMO.read_text(encoding="utf-8")
    assert "const DATA = {" in page and "/*DATA*/" not in page
    for word in ("evacuat", "safe zone", "guarantees 95", "state of the art", "real-time"):
        assert word not in page.lower(), word  # the wording rules of docs/evaluation.md
