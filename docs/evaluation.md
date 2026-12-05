# Evaluation

## Metrics

- **Realised miss rate** on test crops, using the same definition the cutoff was calibrated for. It is always shown **next to the flagged area**, meaning flagged valid pixels as a share of all valid pixels.
- **New-fire miss rate:** the same, counting only fire pixels that were not burning today.
- **Average precision (AP)** for how well a model ranks pixels.
- **AUROC** only for comparison with the anchor paper. With about 99 % non-fire pixels it looks good for almost any model.
- **Precision, recall and F1** only for comparison with published numbers.
- **Every results table has a persistence row.**
- **Unknown pixels** never count.
- **Uncertainty:**
  - a bootstrap over test crops with 1,000 resamples (optimistic, because crops from one fire are related);
  - the spread across training seeds.

Not used:
- accuracy, which is meaningless at 1 % fire;
- the false-positive rate, which is almost the same as flagged area here.

## Validity checks

1. **Random re-splits (sanity check).**
   - Pool the calibration and test crops.
   - 1,000 times: draw a random calibration set (from 100 crops up to the full set), calibrate, and measure on the rest.
   - For every CRC-based rule, the **average** realised miss rate must be at most α, within simulation error. If it isn't, the code has a bug.
   - This check says nothing about new fires, because one fire can sit on both sides.
2. **Official split (realistic check).**
   - Calibrate on the calibration half of the official eval split and report on the official test split, which covers different time windows.
   - Then swap the two.
   - Each is a single draw, so a small excess over α can be chance.
3. ***If time:* block re-splits.** Like check 1, but move whole chunks of consecutive records together, so that crops of the same fire stay on one side.

**Test the calibration code before touching NDWS:**
- on synthetic crops with known answers;
- against a brute-force search over cutoffs;
- against MAPIE's risk-control functions (Taquet 2022).

A teammate who didn't write the rule reviews it.

## Experiments

### 1 · Data check (week 1)

- **Do:**
  - convert the data;
  - run the checks in [data §6](data.md);
  - reproduce persistence precision and recall (35.7 % / 27.3 %);
  - run the distance buffer through calibration end to end.
- **Done when** the numbers are in and persistence matches within about 1.5 points, or the gap is explained.
- **Status:** done on 2026-11-15. Persistence matches exactly on full tiles; the numbers are in [data §6](data.md).
- **Buffer end to end** (cutoffs picked on calibration crops, measured on validation crops; the test crops stay untouched):
  - 25 % of the calibration crops with fire tomorrow have no fire today inside the window, and they hold 14 % of tomorrow's fire. The window-only buffer can't rank anything in them, so every rule flags everything at 5 % and at 10 %.
  - Measuring distance on the whole tile instead, WISER picks a radius of 21–31 km and flags 62–83 % of the land.
  - Persistence also has to flag everything. At the fixed cutoff 0 (today's fire only) it flags 1.5 % of the land and misses 74–78 % of tomorrow's fire, including all new fire.
  - AP on validation crops: buffer 0.218, persistence 0.108.
- **U-Net smoke run** (3 epochs, seed 0, Mac GPU, 10–22 s per epoch, 470,401 parameters):
  - With our own input scaling: validation AP 0.188 → 0.226 → 0.233, already above both buffers (0.22). With WISER capped it flags 84 % of the land at 5 % and 74 % at 10 %.
  - An earlier 3-epoch run with the NDWS authors' scaling reached the same AP (0.235) but flagged 76 % and 64 %. Flagged area after 3 epochs is noisy; only full training with several seeds can compare settings.
  - At the fixed cutoff 0 (probability 0.5) it flags nothing and misses all fire: with fire at about 3 % of pixels, no pixel reaches 50 %.
- **First full U-Net run, and a leak in our validation set** (50 epochs, 11 min, validation then carved from the train split):
  - Validation AP rose from 0.19 to 0.385 and was still creeping up at epoch 50, so early stopping never triggered.
  - On the calibration crops, from weeks the model never trained on, its AP was only 0.219 (whole-tile buffer: 0.222 on validation, 0.183 on calibration).
  - Validation tiles came from the same weeks as the training tiles, so they shared fires and places with them, and the model was partly memorising those. Validation over-rated it, early stopping had a misleading yardstick, and WISER's cutoff (picked on the harder calibration crops) missed only 2.4 % on validation against a 5 % target.
  - Fix (decision 22): validation is now half of the official eval split, so validation, calibration and test all come from weeks the model never trains on. The earlier validation numbers are kept here only as the record of this finding.
- **Retraining and tuning with the new validation half** (seed 0):
  - The original settings now stop early: best validation AP 0.245 at epoch 11, stopped at 18. On weeks it never saw, the model learns its useful patterns in about 10 epochs.
  - Five settings compared on validation AP: 50 planned epochs 0.245; 15 epochs 0.242; 15 epochs with learning rate 3e-4 0.229; **15 epochs with weight decay 0.01: 0.250** (steady after its peak, 3 minutes); 30 epochs with learning rate 3e-4 and weight decay 0.01: 0.236. Differences under about 0.01 are within noise; the smaller learning rate clearly hurts.
  - Chosen (decision 23): 15 epochs, learning rate 1e-3, weight decay 0.01.
- **U-Net against the buffers** (cutoff picked on the calibration half, measured on the validation half; AP 0.250 vs 0.180 for the whole-tile buffer):

  | Target, capped | buffer_window | buffer_tile | U-Net |
  |---|---|---|---|
  | 5 % | flags 100 % | missed 6.4 %, flags 76 % | missed 4.7 %, flags 71 % |
  | 10 % | flags 100 % | missed 11.1 %, flags 63 % | missed 9.3 %, flags 58 % |

  The U-Net flags about 5 points less land while seeing only the window. The whole-tile buffer landed above its targets on this single validation draw, and the older pixel-pooled rule overshot most (14.1 % missed against a 10 % target); experiment 2 will check averages over many draws. At the fixed cutoff 0 the U-Net flags almost nothing and misses 98 % of fire.
- **Three U-Net seeds** (tuned settings; same calibration and validation halves):

  | Seed | Validation AP | 5 %: missed / flagged | 10 %: missed / flagged |
  |---|---|---|---|
  | 0 | 0.250 | 4.7 % / 70.8 % | 9.3 % / 58.0 % |
  | 1 | 0.242 | 5.5 % / 72.5 % | 9.9 % / 58.6 % |
  | 2 | 0.237 | 4.5 % / 73.0 % | 8.8 % / 60.7 % |
  | Mean ± spread | 0.243 ± 0.007 | 4.9 % / 72.1 % ± 1.2 | 9.3 % / 59.1 % ± 1.5 |

  The U-Net flags about 4 points less land than the whole-tile buffer at 5 % (72 % vs 76 %) and about 3.5 points less at 10 % (59 % vs 63 %): roughly three times the seed-to-seed spread, so the gap looks real but modest. Seed 0 won the tuning, so its numbers are slightly flattering; seeds 1 and 2 are fresh.
- **Fire-only U-Net** (same network and settings, today's fire as its only input; seeds 0-2):
  - Validation AP 0.203 ± 0.001, against 0.243 ± 0.007 for the full U-Net.
  - With WISER capped it flags 84 % ± 3 of the land at 5 % and 69 % ± 4 at 10 % (missed 4.4 % and 9.2 %), against 72 % and 59 % for the full U-Net.
  - So the other 11 layers (weather, fuel dryness, vegetation, terrain, population) do help: about 10-12 points less land at the same promise, several times the seed spread. This differs from reports that a fire-only model matches the full one (Fitzgerald 2023, *reported*).
  - With the same information, the fire-only U-Net beats the window-only buffer by far (84 % vs 100 % at 5 %), but it flags more than the whole-tile buffer (76 %), which also sees today's fire outside the window.
- **Tree model** (scikit-learn gradient-boosted trees on 15 per-pixel features; seeds 0-2, 13 s each, 60-111 trees):
  - Validation AP 0.164 (0.180 / 0.155 / 0.156), lower than the U-Net's 0.243.
  - Yet with WISER capped it flags the least land of all: 62 % ± 1 at 5 % and 49 % ± 1 at 10 % (missed 5.1 % and 10.1 %), against 72 % and 59 % for the U-Net.
  - Why: AP rewards ranking the easy fire pixels (next to today's fire) at the top; keeping a 90-95 % promise depends on the hardest ones. 31 % of validation windows have no fire today inside them and hold 14 % of tomorrow's fire. To catch 90 % of all fire, the trees catch 92 % of the fire in those windows, while U-Net seeds catch only 60-66 %: the trees use each pixel's own weather and fuel, while the U-Net mostly predicts fire next to today's fire.
  - So a model chosen for the best AP is not the model that keeps the promise with the least land. Selecting and early-stopping models on validation flagged area at the target would match the project's goal better (decision 24, adopted).
- **U-Net and fire-only U-Net chosen by land needed** (decision 24; 3 seeds each; the AP-chosen runs are kept in `outputs/tuning/`):

  | Model (3 seeds) | AP | 5 %: missed / flagged | 10 %: missed / flagged |
  |---|---|---|---|
  | Trees | 0.164 | 5.1 % / 62 % ± 1 | 10.1 % / 49 % ± 1 |
  | U-Net, chosen by land | 0.237 | 4.4 % / 74 % ± 1 | 8.6 % / 60 % ± 1.5 |
  | U-Net, chosen by AP | 0.243 | 4.9 % / 72 % ± 1 | 9.3 % / 59 % ± 1.5 |
  | Fire-only U-Net, chosen by land | 0.201 | 4.3 % / 82 % ± 0.3 | 9.0 % / 67 % ± 0.5 |

  - Measured on the validation half alone, the land-chosen epochs looked better (56.7 % of the land at 10 %, against 58.7 %), but with the cutoff picked on the calibration half they flag about the same as the AP-chosen ones: the differences are within the seed spread. Choosing the best-looking epoch on validation flatters it there.
  - So the U-Net's handicap is structural (fire away from today's fire), not a matter of which epoch is kept. The trees stay about 10 points ahead on land; the U-Net stays the best ranker. Decision 24 stays, because it measures what the project cares about.

### 2 · Does it hold? (RQ1)

- **Do:** run the rules of [method §5](method.md) on the scores of both main models (trees and Tiny U-Net) at α = 5 % and 10 %. Use validity checks 1 and 2.
- **Output:**
  - for each rule: realised per-crop, pooled, capped and new-fire miss rates, and flagged area;
  - a plot of the average realised miss rate minus α against calibration-set size.
- **Expect:**
  - the CRC rules pass the sanity check;
  - the pixel-pooled rule may exceed α, especially with small calibration sets;
  - per-crop control flags much more area than capped at the same α.
- **Status:** run on 2026-12-05 on the Grace cluster, from a fresh clone, with the settings locked in decision 26 (`outputs/results.csv`, figure `validity.png`). The data step reproduced the week-1 numbers exactly, including persistence at 35.72 % / 27.28 %.
- **Check 1, random re-splits** (calibration and test crops pooled, 2,586 crops; 1,000 splits per size; seed 0 of the trees, the U-Net and the whole-tile buffer). Average realised miss rate minus its target, in points; the simulation error is at most 0.14 points:

  | Rule (its own miss rate) | 100 crops | 200 | 400 | 800 | 1,293 |
  |---|---|---|---|---|---|
  | WISER capped | −1.3 to −1.7 | −0.8 to −0.9 | −0.4 to −0.5 | −0.1 to −0.2 | −0.1 to −0.2 |
  | Per-crop CRC | −0.5 to −0.9 | −0.4 | −0.2 | −0.0 to −0.1 | −0.1 |
  | WISER + populated cutoff (populated, per-crop, target α/2) | −2.5 to −3.7 | −1.6 to −2.1 | −0.7 to −0.9 | −0.4 | −0.2 to −0.3 |
  | WISER pooled | −α (flags everything) | −α | −5 / −7.7 | −4 | −2.4 to −2.5 |
  | Pixel-pooled (Dayan 2026) | **+0.4 to +1.3** | **+0.1 to +0.6** | +0.1 to +0.3 | +0.1 to +0.2 | +0.0 to +0.1 |

  - Every CRC rule keeps its promise on average, for all three models, both α and every calibration size, so the code passes the sanity check. The populated cutoff's other pixels also stay under α (capped, 8.4–9.9 % at α = 10 %).
  - The pixel-pooled rule is above its target on average at every size, by up to 1.3 points with 100 calibration crops (U-Net). The excess shrinks as the calibration set grows, as expected from its missing margin and its treating pixels as independent.
  - WISER pooled is unusable at this data size: a crop counts as its fire pixels / 1,024, so its effective sample is tiny and it flags everything until about 400 crops. This is why the capped rule is the main one.
- **Check 2, official split** (cutoffs from the calibration half, measured on the test split; then swapped). Realised miss rate on its own definition, and flagged share of the land; mean over 3 seeds for the trees and the U-Net:

  | Rule, α = 10 % | Trees: cal → test | test → cal | U-Net: cal → test | test → cal | Buffer: cal → test | test → cal |
  |---|---|---|---|---|---|---|
  | WISER capped | 10.5 %, flags 50 % | 9.2 %, 52 % | 9.2 %, 59 % | 10.6 %, 59 % | 10.3 %, 62 % | 9.0 %, 65 % |
  | Per-crop CRC | 12.0 %, 54 % | 8.2 %, 58 % | 10.9 %, 62 % | 9.3 %, 66 % | 12.4 %, 73 % | 7.3 %, 79 % |
  | Pixel-pooled | 8.2 %, 54 % | **12.4 %**, 49 % | 6.7 %, 63 % | **14.7 %**, 54 % | 9.4 %, 52 % | 10.6 %, 51 % |

  - Each direction is a single draw, so a small excess over α can be chance (the bootstrap interval for the trees' capped rate, seed 0, is 9.6–12.3 %). The CRC rules land within about 2.5 points of α in both directions. The pixel-pooled rule shows the largest excess (14.7 % against 10 %), and it flags less land because it has no margin.
  - Per-crop CRC needs 3–11 more points of land than capped at the same α, as expected.
  - U-Net seed 2 is the one seed that misses more than α on test (11.8 % capped at α = 10 %, flagging 53 %); seeds 0 and 1 miss 7.8–8.0 % and flag 61–62 %.
  - At the fixed cutoff 0 every learned model flags under 1 % of the land and misses 94–100 % of fire.

### 3 · What does it cost? (RQ2)

- **Do:** apply WISER capped at α = 5 % and 10 % to each model: flag everything, persistence, the two distance buffers (window only and whole tile), gradient-boosted trees, fire-only U-Net and Tiny U-Net.
- **Output:**
  - flagged area for each model, plus the buffer radius in km;
  - AP for each model;
  - a plot of flagged area against α.
- **Expect** (from the validation previews): the trees flag the least land, then the U-Net, then the whole-tile buffer; the fire-only U-Net needs clearly more land than the full one.
- **Result** (test split, WISER capped, cutoffs from the calibration half; mean ± spread over 3 seeds; figure `cost.png`):

  | Model | Test AP | α = 5 %: missed / flagged | α = 10 %: missed / flagged |
  |---|---|---|---|
  | Flag everything | — | 0 % / 100 % | 0 % / 100 % |
  | Persistence | 0.115 | 0 % / 100 % | 0 % / 100 % |
  | Buffer, window only | 0.222 | 0 % / 100 % | 0 % / 100 % |
  | Buffer, whole tile (radius 26 km / 21 km) | 0.227 | 5.4 % / 76 % | 10.3 % / 62 % |
  | Fire-only U-Net | 0.258 ± 0.002 | 3.9 % / 83 % ± 2 | 8.5 % / 68 % ± 1 |
  | Tiny U-Net | 0.275 ± 0.006 | 5.0 % / 72 % ± 5 | 9.2 % / 59 % ± 5 |
  | **Gradient-boosted trees** | 0.209 ± 0.017 | 5.1 % / **64 % ± 1** | 10.5 % / **50 % ± 1** |

  - As expected: the trees flag the least land (about 9 points less than the U-Net and 13 less than the whole-tile buffer at α = 10 %), even though the U-Net ranks pixels best (AP 0.275 against 0.209).
  - The U-Net's land varies more across seeds on test than on validation (53–62 % at α = 10 %), so its gap to the buffer (4 points) is within the seed spread; the trees' lead is not.
  - Persistence and the window-only buffer have to flag everything up to α = 15 %: a quarter of the crops have tomorrow's fire but none today inside the window.
  - AUROC is 0.84–0.86 for every model except persistence (0.62), which shows why it is not used to rank them.

### 4 · Where are the misses, and who is near them? (RQ3)

**Miss breakdown** for both main models and the buffer, at the WISER cutoff:
- misses by distance from today's fire (0, 1, 2–3, > 3 km);
- misses on new versus continuing fire;
- four example crops, picked by a rule fixed in advance:
  - the median-miss crop;
  - a 90th-percentile failure;
  - a crop with populated fire;
  - the crop where the buffer and the U-Net differ most in flagged area.

**Exposure.** Compare three options:
- the standard cutoff;
- two cutoffs, stricter in populated pixels;
- flagging every populated pixel.

For each option, report the miss rate in populated pixels, the overall miss rate and the flagged area. Break all of them down by density class.

**Expect:**
- most misses are new fire 2 km or more from today's fire;
- the two-cutoff version meets its stricter target while flagging less than "flag every populated pixel".

**Result: where the misses are** (WISER capped, α = 10 %, test split; figure `misses.png`):
- 40 % of tomorrow's fire is more than 3 km from today's nearest detected fire (on the whole tile), and 96–100 % of the misses are there. Within that band the models miss 16–23 % of fire; within 3 km they miss under 2 %.
- Continuing fire (burning today and tomorrow) is essentially never missed. All the misses are new fire (8.7–12.5 % of it).
- The trees miss more of the far fire (23 %) than the U-Net (19 %) or the buffer (16 %), but flag much less land overall: they spend their margin differently.
- The four example crops follow the rule fixed in advance (figure `examples.png`). Most crops have a small fire with nothing missed, so the "median-miss crop" misses 0 %; the 90th-percentile failure misses 1 of 3 fire pixels.

**Result: exposure** (populated = GPWv4 ≥ 10 people/km²; α_pop = α/2; test split, mean over seeds; figure `exposure.png`):

| α = 10 % | Missed in populated pixels (per-crop) | Missed elsewhere (capped) | Flagged land | Flagged populated land |
|---|---|---|---|---|
| Trees: one cutoff | 40.4 % | 8.7 % | 49.7 % | 22.5 % |
| Trees: two cutoffs | **3.5 %** | 9.6 % | 55.4 % | 81.2 % |
| Trees: flag every populated pixel | 0 % | 8.7 % | 60.1 % | 100 % |
| U-Net: one cutoff | 20.0 % | 8.6 % | 58.5 % | 55.2 % |
| U-Net: two cutoffs | **2.3 %** | 9.0 % | 61.4 % | 83.2 % |
| U-Net: flag every populated pixel | 0 % | 8.6 % | 64.5 % | 100 % |
| Buffer: two cutoffs | 7.9 % | 9.4 % | 64.9 % | 77.2 % |

- With one cutoff, populated fire is missed far more often than fire overall: 20–40 % per crop for the learned models (33 % for the buffer). By density class, the trees miss 43 % of fire in 10–100 people/km² cells and 48 % above 100, against 8–9 % in emptier cells; they flag only 9 % of the densest land.
- The two-cutoff version brings populated misses to 2.3–3.5 % for the learned models (target 5 %) for 3–6 more points of land, about half of what flagging every populated pixel costs (+6–10 points).
- On single draws it does not always land under α_pop: 7.9 % for the buffer (cal → test) and 6.0–7.6 % for the trees and the U-Net in the swapped direction, with only about 200 crops holding populated fire. On average over re-splits it stays under its target (check 1).
- At α = 5 % (α_pop = 2.5 %): one cutoff misses 8–21 % of populated fire; two cutoffs 0.5–2.0 %, for 1.4–3 more points of land.

### 5 · Demo (weeks 4–5)

**Required:** a static HTML gallery of test crops, built by one command from the saved scores and results.
- Each crop has four panels: observed fire, flagged area, missed fire and population.
- You can switch between WISER and at least two baselines: standard per-crop CRC and the pixel-pooled rule.
- You can filter by distance band, density class and fire size.

**Optional:** a small local viewer with an α slider.

The wording rules below apply to the demo too.

**Status:** built by `python -m wiser.demo` (`outputs/demo/index.html`, 97 test crops: the 4 examples plus up to 40 of each fire size; only 13 test crops have a large fire). It has the required panels, rules and filters, plus the two-cutoff rule; the α choice is limited to 5 % and 10 %.

## Fix before experiment 2

Before the first calibration that touches test data, record these in the decisions table in [plan](plan.md):
- the main models (trees and Tiny U-Net) and how models are chosen (decision 24);
- the α values;
- the cap `c`;
- τ and α_pop;
- the crop seed;
- the validation carve-out;
- the example-selection rule.

Anything changed after that is labelled *exploratory*.

**Status:** recorded as decision 26 in [plan](plan.md) on 2026-12-05.

## How to word results

| Avoid | Say instead |
|---|---|
| evacuation map, EVACUATE zone | risk-controlled next-day fire map; decision-support map |
| safe zone, low-risk zone | not flagged (not an all-clear) |
| "guarantees 95 % of fires are detected" | "keeps the expected miss rate of MODIS-detected next-day fire pixels at most 5 %, for crops like the calibration crops" |
| fire front, perimeter | next-day fire detections; distance from today's detected fire |
| people at risk, lives protected | miss rate in populated pixels (population-density proxy, GPWv4, 1 km) |
| leakage-free split | window-disjoint split |
| our theorem, novel guarantee | follows directly from the CRC theorem (Angelopoulos et al. 2024) |
| outperforms, state of the art | flags x % less area than … at the same α |
| real-time, operational | retrospective benchmark on NDWS |

Also:
- **State the guarantee in full once.** It must say what is averaged, "in expectation", "MODIS-detected", and "for crops like the calibration crops (NDWS crops with fire on both days)". After that, a short form is fine.
- **Always give the flagged area** next to a miss rate.
- **Hedge novelty claims** with "to our knowledge, as of <date>", and make them only after a fresh literature check.
