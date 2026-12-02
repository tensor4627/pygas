# CV-only model contract

## Dual ABI

The `.pt` dictionary behavior is unchanged. `.pt2` intentionally uses the Bias/CVOnly six-input ABI and returns the same four tensors, with exact zero bias/forces/virial. The manifest must identify output level, component order, units, reducer, atom order, neighbor limit, and dynamic edge range. A loader may synthesize empty history only for route `cvonly`.

## ABI separation

`CVOnlyProcedure` reads `positions`, `cell`, and `side_array` and writes `cv_now`, zero scalar `bias`, zero `(N,3)` `forces`, and zero nine-value `virial`. Extra history keys are accepted but not required.

The config helper's `--mode cvonly` selects `GASMD`, with its bias-route
log schema. GPU-Sampling also accepts `Monitor MODEL CONFIG.yaml` for
observation at the initial step and at `cv_log_interval`. It reads
`cv_now` and writes only the CV components, with no bias or step columns.
Configure the cutoff and neighbor capacity with `neighbor_rc` and
`max_neighbors`; set `cv_log_path` for a specific output name. The defaults
for this route are `cv_log_interval: 100` and `cv_log_path: MonCVlog.txt`.
Use the selected `.pt` or `.pt2` path for `MODEL` on a compatible build.

For `PathSampling` or `FFSampling` stopping, use a model that implements
`status` and `commitor`.

## Output manifest

Declare:

- ordered component names and flattened `cv_dim`;
- `level: structure|atom`;
- tensor shape before flattening;
- unit and scale;
- atom indices/types and required ordering;
- reducer for per-edge or per-atom intermediates;
- neighbor cutoff and periodic convention.

Common `(N,)` outputs include coordination, Q4/Q6, tetrahedrality, and environment similarity. `CellParam6d` is a six-value structure vector; NEP descriptors are `(N,F)`. Tuple-returning selection/group layers require an explicit downstream operation.

## Checks

For a model build, test empty edges, a known small structure, wrapped translation where periodicity applies, changed atom order rejection, output shape stability, float64 CPU, and saved/reloaded TorchScript. Run relevant local tests for code changes. For GPUMD deployment or a change affecting GPU/ABI behavior, additionally test the target CUDA/LibTorch environment; CPU success alone does not establish GPU readiness. Report unavailable required checks explicitly. Use explicit output-level attachment when annotating a trajectory with any one-dimensional length-`N` result; annotation is not required for a model-only task.
