# Engineering

The code is meant to stay small: one folder, one module per job, four commands.

Every module is written and tested. `evaluate.py` runs experiments 2-4 (validity checks 1 and 2, cost, misses, exposure) on the saved scores, `figures.py` draws the figures and `demo.py` builds the gallery. The end-to-end test runs all three on a small fake dataset. A U-Net epoch takes 11–22 s on an M4 laptop's GPU; the final runs go on the Grace cluster (below).

## Layout

```
wiser-wildfire-risk/
├── README.md          # what the project is, and how to set it up
├── requirements.txt   # Python packages
├── docs/              # plan, method, data notes, proposal.pdf
├── wiser/             # all the code, one module per job
│   ├── data.py        # convert NDWS, crops, derived features, data checks
│   ├── models.py      # persistence, distance buffer, trees, U-Net
│   ├── train.py       # train a model and save its scores
│   ├── calibrate.py   # the WISER rule and the comparison rules
│   ├── metrics.py     # miss rates, flagged area, AP
│   ├── evaluate.py    # the experiments: checks, results table
│   ├── figures.py     # the figures, from saved results only
│   └── demo.py        # the HTML gallery
├── hprc/              # Slurm scripts for the Grace cluster
├── tests/             # tests, run with: python -m pytest
├── data/              # raw NDWS download (not in git)
└── outputs/           # converted data, scores, results, figures, demo (not in git)
```

## Running it

Run these from the repository root, in order:

| Step | Command | Writes |
|---|---|---|
| 1. Prepare the data | `python -m wiser.data` | `outputs/data/` |
| 2. Train a model | `python -m wiser.train --model unet --seed 0` | `outputs/scores/unet_seed0/` |
| 3. Run the experiments | `python -m wiser.evaluate` | `outputs/results.csv`, `outputs/summary.csv`, `outputs/examples.csv`, `outputs/figures/` |
| 4. Build the demo | `python -m wiser.demo` | `outputs/demo/index.html` |

- Step 2 runs once for each model and seed. The baselines need no training: `--model persistence`, `--model buffer_window` or `--model buffer_tile`.
- Steps 3 and 4 only read saved files, so they are quick to re-run.
- Run the tests with `python -m pytest`.

## Running it on Grace (TAMU HPRC)

All final results are made on the Grace cluster (decision 27), from one fresh clone. Clone under `$SCRATCH`, because home is too small for the data.

```bash
cd $SCRATCH
git clone -b experiments https://github.com/sahil-gidwani/wiser-wildfire-risk.git
cd wiser-wildfire-risk
bash hprc/setup.sh        # once, on a login node: Python module, .venv, packages, NDWS download
bash hprc/submit_all.sh   # data -> 6 CPU runs + 6 GPU runs -> experiments, figures, demo
squeue -u $USER           # logs are in logs/
```

| Script | What it runs | Resources |
|---|---|---|
| `hprc/data.slurm` | `python -m wiser.data` | 4 CPUs, 32 GB |
| `hprc/train_cpu.slurm` | persistence, both buffers, trees seeds 0-2 (array of 6) | 16 CPUs, 64 GB each |
| `hprc/train_gpu.slurm` | `unet` and `unet_fire`, seeds 0-2 (array of 6) | 1 A100 each |
| `hprc/evaluate.slurm` | `wiser.evaluate`, then `wiser.demo` | 24 CPUs, 96 GB |

- If the Python module in `hprc/env.sh` is not available, pick one from `module spider Python` and set `WISER_MODULES`.
- To rerun only the later steps, use `SKIP_DATA=1 bash hprc/submit_all.sh`, or `sbatch hprc/evaluate.slurm` alone.
- Copy the results back with `scp -r <netid>@grace.hprc.tamu.edu:/scratch/user/<netid>/wiser-wildfire-risk/outputs/{results.csv,summary.csv,examples.csv,figures,demo} outputs/`.

## Keeping the code simple

- **One module per job.** Add a new file only when an existing one gets too long to read comfortably.
- **Plain functions** that take and return NumPy arrays. Use classes only where PyTorch needs them, i.e. the U-Net.
- **Settings are constants** at the top of the module that uses them. Only `train` takes command-line arguments (`--model`, `--seed`).
- **No frameworks beyond PyTorch:** no config systems and no experiment trackers.

## Files passed between steps

| File | Written by | Contents |
|---|---|---|
| `outputs/data/` | `wiser.data` | `inputs.npy`: float32 `[N, 12, 64, 64]`<br>`labels.npy`: int8 `[N, 64, 64]`<br>`tiles.csv`: one row per tile, with split, role, crop offset, counts and an `is_copy` flag for exact repeats<br>`stats.json`: the input scaling, worked out from the training tiles |
| `outputs/scores/<model>_seed<k>/` | `wiser.train` | `scores.npy`: float32 logits for every validation, calibration and test crop<br>`tile_ids.npy`<br>`meta.json`: model, seed, training time, settings and per-epoch history<br>`model.pt`: the trained weights (learned models only) |
| `outputs/results.csv` | `wiser.evaluate` | One row per (model, rule, α, check, metric), with the value and its interval |

Rules for these files:
- Calibration and metrics are computed only from saved scores, never inside training code.
- That computation runs in NumPy, in float64, on the CPU.
- Figures and the demo read only these files.

## Environment

The setup commands are in the root [README](../README.md).

- **Python 3.12 or 3.13.**
- **Versions:** `requirements.txt` lists minimum versions. Once everything installs on one laptop, pin the exact versions with `pip freeze`, so all three laptops match.
- **LightGBM** is optional and commented out in `requirements.txt`. scikit-learn's `HistGradientBoostingClassifier` does the same job.

## Pitfalls

| Pitfall | How to avoid it |
|---|---|
| PyTorch and LightGBM clash over OpenMP when both are imported in one process on macOS | Run them in separate processes, or use scikit-learn's `HistGradientBoostingClassifier` |
| MPS has no float64, and some operations fall back to the CPU | Train in float32; compute metrics on the CPU in float64 |
| DataLoader workers hang on macOS | Use `num_workers=0` with memory-mapped arrays |
| TFRecord parsing errors | Check the GZIP compression and the 64 × 64 feature spec on one record first |
| Per-pixel tables for the trees get large (about 2.9 GB) | Train on a 5–10 % sample of pixels, and score in chunks |
| Disk space | Allow for the raw data (about 4 GB), the converted data (about 3.7 GB) and the scores |

## Reproducibility

- Seeds are command-line arguments, and they are saved in `meta.json`.
- The four commands above rebuild everything.
- Before submitting, run them from a fresh clone.

## Licences

| Material | Licence | What we may do |
|---|---|---|
| This repository | GPL-3.0 | — |
| NDWS data | CC BY 4.0 | Use it; cite Huot et al. 2022 |
| NDWS code | Apache-2.0 | Adapt snippets, with attribution |
| The anchor paper's repository | None | Read it only; don't copy its code |
| MAPIE | BSD-3-Clause | Use it as a dependency |
