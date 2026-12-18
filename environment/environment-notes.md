# Environment notes

The analysis was developed with Python and scientific packages listed in
`../pyproject.toml`. Exact package versions used for the manuscript should be
recorded in the release environment (for example, with `uv lock` or
`pip freeze`) before a public release.

## Installation

```bash
cd MYD-Ecosystem-Stability
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Some geospatial packages, especially GDAL and Cartopy, may require platform
libraries. The release has not been validated on every operating system.
Some preprocessing notebook cells import `osgeo`. Install GDAL's Python bindings
using a package manager appropriate for your platform, matching the installed
GDAL system library; these bindings are not installed by `requirements.txt`.

## Reproducibility cautions

- The original notebooks and several scripts contain hard-coded
  `E:\\MYD_And_ES` paths. Update paths before running them on another machine.
- The release contains no raw or derived data. See `docs/data_sources.md` for
  official source links and expected local inputs.
- Formal figure scripts can overwrite files under the project `res/figures`
  directory. Run them only after making a backup of generated products.
- Randomized robustness checks should be run with the documented random seed
  and bootstrap count recorded in the final release metadata.

