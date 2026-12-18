# MYD and ecosystem stability analysis code

This repository contains the analysis scripts and notebooks for the manuscript
**“Nonlinear, moisture-dependent responses of ecosystem resistance and resilience
to cumulative multi-year drought.”** It is organized by analysis stage and does
not contain raw public datasets, local ancillary rasters, NetCDF files, derived
result tables, or rendered figures.

## Contents

- `preprocessing/` — aridity masks and multi-product harmonization.
- `myd_detection/` — monthly and annual MYD detection and catalogue comparison.
- `ecosystem_stability/` — kNDVI response screening and stability metrics.
- `threshold_analysis/` — threshold models and diagnostic notebook workflows.
- `robustness_checks/` — C1 and C4–C7 robustness analyses.
- `figures/main/` — scripts for Figures 2–8.
- `figures/supplementary/` — scripts for Figures S1–S32.
- `docs/` — workflow, reproducibility, and data-source documentation.
- `environment/` — installation and platform notes.

## Data and outputs

Download links and dataset DOIs are listed in [`docs/data_sources.md`](docs/data_sources.md).
The expected local products include `res/SPEI_MERGED.nc`,
`res/NDVI_MERGED.nc`, `res/aridity_masks.nc`, MYD event cubes, and selected
scheme tables. These products are deliberately excluded from this repository.

Generated figures and source tables normally go under the project
`res/figures/` directory. Back up that directory before running figure scripts.

## Reproduction order

Follow [`docs/workflow.md`](docs/workflow.md) and read
[`docs/reproducibility_notes.md`](docs/reproducibility_notes.md) before running
any notebook. Several original files still contain hard-coded
`E:\\MYD_And_ES` paths, and cross-platform reproduction has not yet been fully
validated.

## Installation and local paths

Use Python 3.10 or later and install the analysis dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `res/` in the repository root for local inputs and intermediate products.
Figure scripts resolve that root from their location in `figures/main/` or
`figures/supplementary/`; robustness scripts use the parent of
`robustness_checks/`. Update the hard-coded paths in the earlier scripts and
notebooks before running them. The original preprocessing mask inputs are
expected in the repository root.

This is a source release, not a fully automated reproduction package. Several
analysis stages require interactive notebook execution and existing intermediate
tables. No end-to-end reproduction has been performed for this release.

## Availability

The public repository is
https://github.com/YCWang073/MYD-Ecosystem-Stability.
No Zenodo archive or DOI has been created for this release.

