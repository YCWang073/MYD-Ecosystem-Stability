# Reproducibility notes

- The code release is source-only. It does not redistribute public datasets,
  derived event cubes, pixel tables, or figure source data.
- Relative HH/HL/LH/LL labels are quantile-based categories of Rt and Rs, not
  absolute ecological states.
- `Dose_Total` is the original unweighted `log1p(I_sum_abs)` metric. The
  area-weighted C1 metric is an explicitly separate robustness analysis.
- Event-zone records can share an `Event_ID`; treat event clustering when
  interpreting inferential statistics.
- Unrecovered T2 values are censored/proxy information and should be reported
  together with unrecovered fractions.
- Figure scripts and notebooks may perform work at import or top level. Treat
  them as executable workflows rather than importable libraries.
- `threshold_analysis/plot.py` contains exploratory and schematic plotting
  blocks. It is not part of the formal manuscript figure workflow.
- Before publication, add a machine-readable release manifest containing input
  dataset versions, checksums, package versions, random seeds, and the final
  Git commit/Zenodo DOI.

