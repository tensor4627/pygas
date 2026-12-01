# Deployed GPU-Sampling contract

## Backend selection and hard gates

The sampling keyword syntax is unchanged and selects the loader by `.pt` or `.pt2` suffix. `.pt` uses the existing dictionary ABI. `.pt2` uses ordered tensors and requires a sibling manifest. Before its first call, validate schema/ABI/route/names, hash, PyTorch 2.13 base version, CUDA major/minor, C++ ABI, compute capability, dtype/stride, atom/CV dimensions, dynamic edge/history ranges, and OPES capacity. Missing or inconsistent metadata, overflow, or toolchain mismatch is fatal and must not fall back.

For new AOTI deployment, relevant exporter/ABI/loader changes, and requested backend parity, numerical gates are eager vs `.pt` vs Python `.pt2` vs independent C++ `.pt2`, normally `rtol=atol=1e-10`; status, shapes, integer state and deposition/restart steps are exact. Check edges `0,1,2,normal,max,overflow`, history `0,1,max`, non-orthogonal cells and periodic translations. Apply the implementation regression matrix to relevant changes; routine checks of existing artifacts validate the selected format and actual inputs. New v2 bundles still include both default formats, and unavailable selected-AOTI gates remain explicit blockers to claiming that AOTI deployment validated.

## Bias route

`GASMD model.pt GAScfg.yaml [GASGaussian.txt]` inserts positions, cell, side array, CV/bias histories, and saved history count. It reads `cv_now`, `bias`, `forces`, and `virial`. The model is loaded on CUDA and runtime floating tensors are float64.

Bias config keys are `max_cv_nums`, `cv_size`, `cv_storage_interval`, `cv_change_interval`, `cv_log_interval`, `neighbor_rc`, `max_neighbors`, `n_atoms`, and `debug_interval`. `MetaCell` and `Observe` are presence flags.

## Monitor route

`PathSampling model.pt GAScfg.yaml` and `FFSampling model.pt GAScfg.yaml` insert only positions, cell, and side array. They read `commitor` and `status`. Monitor config parsing currently requires the same common keys even when several are unused.

## Static checks

- Structure atom count must equal both model assumptions and `n_atoms`.
- Atomic-number order must match any serialized type/index buffers.
- `neighbor_rc` must cover all CV cutoffs.
- `max_neighbors` needs a measured margin. Verify the selected kernel's capacity/overflow behavior; Python validation alone does not prove GPU neighbor safety.
- `cv_storage_interval`, `cv_change_interval`, and `cv_log_interval` must be positive. Zero disables periodic output for `debug_interval` and `opes_state_interval`. For OPES continuation, verify the checkpoint against the matching full-step atomic file. Builds supporting exact deposition-step restart produce `<opes_state_path>.xyz`. Older builds use a same-step `dump_restart` output. Validate an actual split trajectory. `max_cv_nums` must cover planned deposited hills.
- Bias `cv_now` or monitor `commitor` length must equal `cv_size`.
- Bias output has scalar bias, `(N,3)` forces, and nine virial values.
- Monitor output has scalar status and one-dimensional float64 `commitor`.

## Runtime-only checks

CPU validation cannot cover CUDA-only tensors, libtorch version compatibility, GPU neighbor parity, cell-list duplicate edges, or C++ stopping logic. Run a minimal target-build job within the user's authorized execution scope before claiming production readiness. A preparation-only task can return a complete draft with runtime gates marked `not_run`; it cannot claim those gates passed. Preserve exact-restart validation for routes that promise scientific continuation.

Inspect the user-designated GPU-Sampling branch and exact relevant C++ revision before treating Path/FFS overloads, `target_stage` parsing, terminal-log duplication, or neighbor-capacity behavior as a current defect. Record branch, commit, inspection date, paths, and relevant uncommitted changes. Distinguish source findings, historical validation, and unrun target checks; a historical risk alone does not prove the inspected revision still contains it.

## Neighbor parity cases

Compare ASE and GPUMD on orthorhombic and skewed cells, full and partial PBC, an edge crossing each boundary, directed type filters, empty edges, more than `max_neighbors` neighbors, and boxes producing one through five cell-list bins per periodic dimension.
