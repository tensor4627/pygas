---
name: pygas-reweight-metad
description: Reconstruct WTMetaD rbias, FES, and convergence from pyGAS `.pt`, `.pt2`/manifest metadata, Gaussian histories, or CV logs. Use for reweighting, recovered hills, replica/time-block checks, periodic grids, or reconstruction comparisons.
---

# Reweight pyGAS WTMetaD

## Artifact formats

`pygas reweight` and the convergence helper accept `.pt`, `.pt2`, or manifest. `.pt` keeps module reflection. `.pt2`/manifest reads recorded WTMetaD parameters and ordered CV metadata without executing the deployment package, so offline reweighting is not tied to a CUDA host.

Read [references/reweighting-contract.md](references/reweighting-contract.md). This route supports WT Gaussian modules that serialize `sigma`, `weight`, `scale`, temperature, and bias factor. Apply reconstruction, reconstruction-method validation, and convergence assessment according to the requested scope; missing convergence evidence limits scientific claims rather than preventing a valid reconstruction.

## Prepare inputs

Verify that each `GASGaussian.txt` row is `bias cv0 ... cvD`, that the chosen model contains one compatible WT bias module, and that grid vector lengths match `D`. Use `--bias-name` when several Gaussian modules match.

The MetaD/GASMD `GASCVlog` contains `bias, CV..., mean_force` at `cv_log_interval`. Gaussian files contain one deposited hill per row at `cv_storage_interval`. Use the Gaussian file for reweighting. Recovering hills from a compatible CV log is a separate step described below. For independent OPES logs use `$pygas-opes`.

Create `fes.yaml` with `grid_min`, `grid_max`, `grid_bins` (or `grid_num`), and optional `rct_stride`, `cv_labels`, and `max_free_energy`. Reuse scientifically compatible choices from the user's instructions or task inputs and record their source; ask for missing grid/domain definitions that change the scientific result. Keep the grid product below the configured memory guard.

## Run and verify

Run `pygas reweight MODEL.pt [GASGaussian.txt] fes.yaml` from the intended analysis directory with resolved input paths, using the selected artifact/manifest in place of `MODEL.pt`. For reconstruction-only requests, confirm creation of `GASrGaussian.txt`, `GASFES.txt`, and `FES.png`; inspect finite grid coverage and record provenance and sampling limits. Normalize surface comparisons by subtracting each surface minimum.

For requested reconstruction-method validation or relevant implementation changes, use `WTMetaDReweighting.benchmark_reconstruction` to compare direct sum-hills and reweighted surfaces on an overlapping finite region. Report hill count, grid, stride, timing, overlap points, RMSE/MAE, periodic wrap handling, and sampling limitations. Routine reconstruction does not require a separate benchmark or additional simulations.

## Recover CV logs and assess convergence

When convergence assessment or hill recovery is requested for compatible one-dimensional GPUMD CV logs, run from the repository root with resolved task paths:

```text
python agents/skills/pygas-reweight-metad/scripts/analyze_cvlog_convergence.py MODEL.pt GAScfg.yaml GASCVlog-*.txt --output-dir workspace/TASK/analysis/fes-analysis
```

The script reads the model temperature, bias factor, Gaussian width/height, and wall domain; recovers hills using GPUMD's storage-before-log ordering; validates the phase by reconstructing recorded node biases; and writes recovered Gaussian files, direct and reweighted curves, time-prefix metrics, replica-overlap metrics, plots, JSON, CSV, and a report.

Interpret local and global convergence separately. A small 75%-to-100% curve change inside a trajectory's sampled support proves only local shape stability. Require overlapping support, repeated transitions, and agreement of independent curves before claiming a global FES. Do not pool replicas from different thermodynamic states or disjoint CV supports merely to obtain a smooth curve. If required replica/log evidence is absent, report the unsupported convergence claim and return completed reconstruction outputs; do not launch new simulations merely to fill that gap.
