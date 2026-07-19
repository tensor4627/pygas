---
name: pygas-build-cv-model
description: Build and test pyGAS `CVOnlyProcedure` TorchScript models that compute fixed-size structure CVs or per-atom CV arrays without applying bias. Use when a trajectory-analysis request has no existing `.pt`, when exporting CV-only observation to the GPUMD `GASMD` route, or when separating offline CV evaluation from MetaD and path/FFS monitor ABIs.
---

# Build a pyGAS CV-Only Model

Read [references/cvonly-contract.md](references/cvonly-contract.md), then adapt `assets/build_cvonly_cn.py`.

## Declare output metadata

For every output declare component name, level (`structure` or `atom`), shape, unit, reducer, atom group/order, neighbor cutoff, and periodic convention. Do not infer level only from a length-`N` vector.

## Build and close

1. Subclass `CVOnlyProcedure` and implement `_cal_cv(pos, cell, side_array)`.
2. Return a tensor with stable shape for every frame. Set `cv_dim` to total flattened values expected by validation/history allocation.
3. Register all persistent indices, types, references, and scales as buffers.
4. Script, save, reload, and validate with `$pygas-check-gpumd-contract --mode cvonly`.
5. Use `$pygas-analyze-trajectory` with explicit `--attach` for trajectory annotation.

For GPUMD logging, package the model through `GASMD`; it returns zero scalar bias, zero `(N,3)` forces, and zero nine-value virial. Do not use it with `PathSampling` or `FFSampling`, which require `status` and `commitor`.

Return the build script, `.pt`, output manifest, cutoff, units, validation result, and annotated trajectory command.
