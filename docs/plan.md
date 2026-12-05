# Plan

The project runs for six weeks, with three people, on laptops only. Dates are indicative until the due date is confirmed.

## Who does what

| Area | Owns | Person |
|---|---|---|
| **Data and baselines** | Conversion, data check, crops, persistence, distance buffer, gradient-boosted trees | to assign |
| **Models and demo** | U-Nets, training runs, saved scores, demo gallery | to assign |
| **Calibration and evaluation** | Calibration code and its tests, metrics, validity checks, experiments 2–4, results table, figures | to assign |

The areas hand over files, not code ([engineering](engineering.md)): converted data → saved scores for each model → one results table. The distance buffer produces scores on day 2, so calibration work can start before any network is trained.

## Timeline

| Week | Dates | Work | Checkpoint |
|---|---|---|---|
| 1 | 16–22 Nov | Download and convert; data check; calibration code with synthetic tests; distance buffer end to end; U-Net smoke run | Data numbers in; persistence reproduced; calibration tests pass |
| 2 | 23–29 Nov | Train the trees, the Tiny U-Net (with seeds) and the fire-only U-Net; teammate review of the WISER rule; fix the settings listed in [evaluation](evaluation.md) | All core scores saved |
| 3 | 30 Nov–6 Dec | Experiments 2 and 3 | Validity and cost results |
| 4 | 7–13 Dec | Experiment 4; demo gallery | Core results done |
| 5 | 14–20 Dec | Finish the demo; "if time" extras; run everything from a fresh clone | Demo and code reproducible |
| 6 | 21–27 Dec | Write-up and polish | Submit |

Hold a 30-minute weekly sync: progress, blockers, and decisions to write down.

**Calendar:** if US holidays apply, week 2 includes 26 Nov and week 6 includes 25 Dec. Treat week 5 as the last full working week.

## If we fall behind

Cut in this order:
1. the optional demo viewer;
2. the "if time" extras;
3. the extra U-Net seeds;
4. the gradient-boosted trees, but only if they cause trouble.

Never cut:
- the data check;
- the persistence and buffer baselines;
- the validity checks;
- the exposure comparison (shrink it if the data is thin);
- the static demo.

## Decisions

| # | Decision | Why | Status |
|---|---|---|---|
| 1 | Laptops only; six weeks; three people | Course constraints | Confirmed by the user (2026-11-14) |
| 2 | Nothing in the proposal is locked | It was an initial draft | Confirmed by the user (2026-11-14) |
| 3 | Deliverables: code, demo, final report | Course requirements | Confirmed by the user (2026-11-15); report format planned later |
| 4 | The headline is what a calibrated next-day fire map can honestly promise, and at what flagged-area cost. Not "evacuation maps". | Labels and resolution can't support evacuation claims | Proposed |
| 5 | NDWS only | Other datasets are too big or don't line up | Proposed |
| 6 | Official split: validation is carved from train, calibration is the official eval split, test is the official test split | Avoids the anchor paper's leakage and data reuse | Changed by decision 22 |
| 7 | Random 32 × 32 crops | Tiles are centred on tomorrow's fire; the data check confirmed it (85 % of tiles burn at the centre) | Proposed |
| 8 | The crop, not the pixel, is the calibration unit | Pixels in a crop are correlated | Proposed |
| 9 | Main rule: WISER capped, starting with `c` = 32. Standard per-crop CRC is the baseline. | Balances small and big fires, with enough data for a small margin | Proposed |
| 10 | Population decides which misses get a stricter target. It is not added as a new input. | It is already an NDWS input, with no predictive value | Proposed |
| 11 | Persistence and the distance buffer appear in every comparison | Today's fire carries most of the signal | Proposed |
| 12 | Models: trees, Tiny U-Net, fire-only U-Net (main models: decision 25). No Swin unless the instructor asks; no ResGNN. | Swin evidence; ResGNN added nothing | Proposed |
| 13 | Write our own code; copy nothing from the anchor paper's repository | It has no licence | Proposed |
| 14 | The wording rules in [evaluation](evaluation.md) apply to the code README and the demo | Avoids overclaiming | Proposed |
| 15 | Keep a 2 MB copy of the proposal at `docs/proposal.pdf`; the 12.9 MB original stays out of the repo | Same slides at the same resolution, a sixth of the size | Confirmed by the user (2026-11-15) |
| 16 | Simple code layout: one `wiser/` folder with one module per job, and a `requirements.txt`. No `src/` and no `pyproject.toml`. | Keeps the code base small and easy to follow ([engineering](engineering.md)) | Confirmed by the user (2026-11-15) |
| 17 | Leave out exact repeat tiles, keeping the first of each group | 860 tiles are exact repeats ([data §6](data.md)); keeping them would count the same fire twice | Proposed |
| 18 | No flips or rotations when training | Flipping an image changes the wind direction; skipping them keeps things simple | Confirmed by the user (2026-11-15) |
| 19 | Report two distance buffers: `buffer_window` (distance inside the window, the same view the models get) and `buffer_tile` (distance on the whole tile) | The window-only buffer flags everything at 5 % and 10 %; the whole-tile one is the tougher, more realistic rule | Confirmed by the user (2026-11-15) |
| 20 | Keep the targets at α = 5 % and 10 %; no easier 20 % target for now | Keep the comparison simple | Confirmed by the user (2026-11-15) |
| 21 | Work out the input scaling from our training tiles, instead of copying the NDWS authors' numbers | No numbers of unknown origin in the code, and nothing taken from calibration or test data | Confirmed by the user (2026-11-15) |
| 22 | Validation is half of the official eval split (chunks of 50 records); calibration is the other half; train is all of the official train split. Replaces the validation part of decision 6. | Validation carved from the train split shares weeks, fires and places with the training tiles and flattered the U-Net (AP 0.38 there against 0.22 on new weeks) | Confirmed by the user (2026-11-15) |
| 23 | U-Net training: 15 epochs, learning rate 1e-3, weight decay 0.01, no flips | Best and steadiest validation AP of five settings tried (see [evaluation](evaluation.md), experiment 1) | Chosen on validation (2026-11-15) |
| 24 | Choose and early-stop models by the land WISER needs to keep the 10 % promise (capped) on the validation crops, not by validation AP | That is what the project cares about; the trees have lower AP but need about 10 points less land than the U-Net | Confirmed by the user (2026-11-15) |
| 25 | Two main models in experiments 2-4: the gradient-boosted trees and the Tiny U-Net | They win on different things (trees: least land; U-Net: best ranking), and the contrast is a finding | Confirmed by the user (2026-11-15) |
| 26 | Settings locked before any calibration touches the test crops: main models trees and Tiny U-Net, chosen by land needed (24, 25); α = 5 % and 10 % (20); cap `c` = 32 (9); τ = 10 people/km²; α_pop = α / 2, so 5 % at the headline α = 10 %; crop seed 0; validation carve-out (22); the example-selection rule of [evaluation](evaluation.md), experiment 4 | Required by "Fix before experiment 2" in [evaluation](evaluation.md). Anything changed after this is labelled *exploratory*. | Confirmed by the user (2026-12-05) |
| 27 | Final runs (all models and seeds, experiments 2-4) run on the TAMU HPRC Grace cluster; laptops stay fine for development | Faster, and every model is retrained from one fresh clone | Confirmed by the user (2026-12-05); changes decision 1 |

## Open questions

| Question | Why it matters | By |
|---|---|---|
| For the instructor: the due date; how code and demo are submitted; the AI-tool policy; whether the change of scope from the proposal is acceptable | Plan and grading | Week 1 |
| Who owns each area? | Accountability | Week 1 |
| Has anyone published per-crop or exposure-aware CRC for wildfire maps since November 2026? | Novelty wording | Week 2 |

## Risks

| Risk | Warning sign | Response |
|---|---|---|
| Per-crop control at α = 5 % flags almost the whole map | Flagged area above 50 % | Lead with α = 10 % and the capped rate. The cost is a finding in itself. |
| Too few populated fire pixels | Fewer than about 200 calibration crops with populated fire (measured: 209 of 937, just enough) | Shrink the exposure experiment and report the shortage |
| Laptop training too slow | Runs take more than three times the estimate | Use smaller models, then free cloud notebooks |
| Bug in the calibration code | The sanity check fails | Synthetic tests, a brute-force check, a MAPIE cross-check, peer review |
| Overclaiming | Banned words in the README or demo | The wording table in [evaluation](evaluation.md) |
| The instructor expects the original plan (Swin, other datasets) | Feedback on scope | Ask in week 1; add a small Swin run if required |
| The pixel-pooled rule looks fine on the full calibration set | Its realised miss rate stays near α | The story doesn't depend on it failing. It still has no guarantee, and small calibration sets may show the gap. |
| Scope creep | Extras started before the core results | Follow the cut order |
