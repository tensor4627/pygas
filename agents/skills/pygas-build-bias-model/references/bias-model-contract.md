# Bias model contract

## Dual ABI

TorchScript keeps `forward(Dict[str, Tensor])`. AOTI receives ordered tensors `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums` and returns `cv_now, bias, forces, virial`. The C++ runner narrows history to the valid prefix and rejects counts outside `0..max_cv_nums`. The export gradient graph returns explicit zero tensors for disconnected structure inputs; it never depends on `.grad`, in-place dictionary mutation, `backward()`, or zero-valued graph links.

## Procedure ABI

GPUMD calls `Dict[str, Tensor] -> Dict[str, Tensor]` with `positions (N,3)`, row-vector `cell (3,3)`, directed `side_array (M,2)`, allocated `cv_traj (H,D)`, allocated `bias_traj (H,)`, and scalar int32 `saved_cv_nums`. Runtime tensors are CUDA float64.

Required outputs are `cv_now (D,)`, scalar `bias`, `forces (N,3)`, and nine flattened `virial` values. The procedure slices histories to `saved_cv_nums`; test empty and nonempty prefixes.

## Bias families

| Class | Purpose | Distinction |
| --- | --- | --- |
| `MetaDGaussianBias` | Ordinary Gaussian hills | Current `forward` still accepts a dummy `bias_traj`. |
| `MetaDPDGaussianBias` | Ordinary periodic-CV hills | Supply one zero-centred difference range per CV via `pdl` in Python or `cv_wrap` in legacy YAML. |
| `WTMetaDGaussianBias` | Well-tempered MetaD | Require `temp > 0` and `bias_factor > 1`. |
| `WTMetaDGaussianCachedWeightsBias` | Exact WTMetaD weight cache | Append-only history; full Gaussian sum remains. |
| `WTMetaDGaussianCachedHistoryBias` | Exact WTMetaD history/weight cache | Pair with `cast_history_internal_dtype: false`; append-only history. |
| `MetaDGaussianCutoffBias` / `WTMetaDGaussianCutoffBias` | Radial compact-support approximation | `cutoff_factor` is a sigma-normalized radius. |
| `MetaDGaussianNeighborListBias` / `WTMetaDGaussianNeighborListBias` | Cutoff plus CV-space Verlet list | Rebuild on history growth or one-skin CV displacement. |
| `MetaDGaussianGridBias` / `WTMetaDGaussianGridBias` | Two-CV non-periodic bias/gradient grid | Approximate; fixed bounds and a matching preseed history are mandatory. |
| `FFWTPDMetaDGaussianBias` | Periodic WTMetaD | Supply the same zero-centred difference ranges as for ordinary periodic hills. |
| `OPESGaussianBias` | Legacy append-only OPES-like KDE | Source compatibility only; not PLUMED-equivalent. |
| `OPESPDGaussianBias` | Legacy periodic append-only KDE | Source compatibility only; not the independent OPES ABI. |
| `FlexibleWallBias` | Fixed or moving quadratic walls | Equal bounds/constants implement an umbrella. |

New PLUMED-style OPES work must use `OPESProcedure`, `$pygas-opes`, and the independent GPU-Sampling `OPES` key.

`scale == 0` removes a component from Gaussian distance evaluation, not from `now_cv`, history, or `cv_size`. Grid requires both scale entries finite and nonzero.

CachedWeights/CachedHistory, CV NeighborList and Grid are TorchScript-only: they have no functional AOTI state ABI. Dual/AOTI export fails before writing files. Save CachedWeights/CachedHistory models cold, or call their bias submodule `reset_cache()` before saving; validate a freshly loaded copy and do not re-save warmed validation state. Grid fails on out-of-bounds CV/new hills and remains experimental: its separately interpolated gradient is not exactly the derivative of the interpolated energy.

The exact legacy Gaussian classes retain `clamp_factor` for source compatibility but do not apply it. Use an explicitly named cutoff class when truncation is intended, and benchmark on the target GPU: dynamic indexing can be slower than a dense low-dimensional sum at 100,000 hills.

## CV composition

- `CoordNum`, `Q4`, `Q6`, `Tetrahedral`, and `EnvSim` normally return `(N,)`. Reduce or preserve them explicitly. `Tetrahedral` requires at least one edge after distance filtering and includes only neighbour pairs with `cos(theta) < 0.9`.
- `Volume` is scalar; `CellParam6d` has six values; NEP descriptors are `(N,F)`.
- `GroupVector`, `ZoneSelect`, and `IdxSelection` can return tuples and need an explicit downstream operation.
- `PCVectorTypesFilter` treats bond types as ordered pairs. Include both `[A,B]` and `[B,A]` when both edge directions are needed.
- `PCVectorLB` applies minimum image in all three dimensions. Partial-PBC and strongly skewed cells require explicit parity tests.
- Some older CVs use a column-cell convention or hard-coded CUDA tensors. Audit `forward` before using torsion, geometric-center, or pair-distance layers in CPU/offline workflows.

## Validation

1. Use a nonsingular cell and at least one relevant edge.
2. Compare a wrapped/translated equivalent structure for periodic CVs.
3. Test `sigma`, `scale`, wrap, history, and `cv_size` dimensions.
4. Confirm Angstrom/eV/K conventions and any CV scale.
5. Check finite outputs and force sign away from a switch boundary.
6. Run relevant local tests for a changed implementation. For GPUMD deployment or a change affecting CUDA execution/history, test the target CUDA/LibTorch contract separately; CPU success alone does not establish GPU readiness. Record an unavailable required environment as blocked and complete independent work without inventing a passing result.

## GPUMD handoff

Use `GASMD MODEL GAScfg.yaml` or its `MetaD` alias, with the selected
`.pt` or `.pt2` path. To continue Gaussian deposition, add the matching
`GASGaussian.txt` as the last argument. The Gaussian file carries hills, so
pair it with the correct atomic restart and preserve the deposition phase.
The `GASCVlog.txt` columns are bias, current CV components, and mean bias-force
magnitude. In `GASGaussian.txt`, the first column is the evaluated bias at
deposition, followed by the hill's CV components.
