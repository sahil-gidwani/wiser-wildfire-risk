# wiser-wildfire-risk
Research on uncertainty-aware wildfire spread prediction, conformal risk control, and exposure-aware evaluation for reliable spatial risk assessment.

## Status

Experiments 1-4 and the demo are done; the results are in [docs/evaluation.md](docs/evaluation.md). Everything was rerun from a fresh clone on the TAMU Grace cluster ([engineering](docs/engineering.md#running-it-on-grace-tamu-hprc)). The final report is written: [report/AI Project Report.pdf](report/AI%20Project%20Report.pdf) (IEEE format; rebuild with `tectonic report/wiser_report.tex`).

**WISER** picks the cutoff for a next-day wildfire map so that the expected share of missed fire pixels stays below a target. It holds misses in populated pixels to a stricter target. We test it on the NDWS dataset and measure how much of the map it has to flag.

Deliverables: the code, a demo and a final report.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Where things are

- `docs/` holds the plan, method and data notes. Start with [docs/README.md](docs/README.md).
- `report/` holds the final report: LaTeX source, bibliography and the compiled PDF.
- `wiser/` holds the code, one module per job. [docs/engineering.md](docs/engineering.md) explains the layout and how to run it.
