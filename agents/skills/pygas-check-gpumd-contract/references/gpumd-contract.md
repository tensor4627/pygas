# Deployed GPU-Sampling contract

## Bias route

`GASMD model.pt GAScfg.yaml [GASGaussian.txt]` inserts positions, cell, side array, CV/bias histories, and saved history count. It reads `cv_now`, `bias`, `forces`, and `virial`. The model is loaded on CUDA and runtime floating tensors are float64.

Bias config keys are `max_cv_nums`, `cv_size`, `cv_storage_interval`, `cv_change_interval`, `cv_log_interval`, `neighbor_rc`, `max_neighbors`, `n_atoms`, and `debug_interval`. `MetaCell` and `Observe` are presence flags.

## Monitor route

`PathSampling model.pt GAScfg.yaml` and `FFSampling model.pt GAScfg.yaml` insert only positions, cell, and side array. They read `commitor` and `status`. Monitor config parsing currently requires the same common keys even when several are unused.

## Static checks

- Structure atom count must equal both model assumptions and `n_atoms`.
- Atomic-number order must match any serialized type/index buffers.
- `neighbor_rc` must cover all CV cutoffs.
- `max_neighbors` needs a measured margin. Current kernels can write past capacity.
- All intervals must be positive; `max_cv_nums` must cover planned deposited hills.
- Bias `cv_now` or monitor `commitor` length must equal `cv_size`.
- Bias output has scalar bias, `(N,3)` forces, and nine virial values.
- Monitor output has scalar status and one-dimensional float64 `commitor`.

## Runtime-only checks

CPU validation cannot cover CUDA-only tensors, libtorch version compatibility, GPU neighbor parity, cell-list duplicate edges, or C++ stopping logic. Run a minimal target-build job before production.

The current monitor C++ has known Path/FFS overload and `target_stage` parsing inconsistencies. Terminal log rows can be duplicated. Treat these as visible warnings until the sibling GPUMD branch is fixed and tested.

## Neighbor parity cases

Compare ASE and GPUMD on orthorhombic and skewed cells, full and partial PBC, an edge crossing each boundary, directed type filters, empty edges, more than `max_neighbors` neighbors, and boxes producing one through five cell-list bins per periodic dimension.
