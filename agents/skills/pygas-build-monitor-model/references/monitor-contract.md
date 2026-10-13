# Monitor model contract

## Dual ABI

The `.pt` output dictionary remains `status` plus `commitor`. The `.pt2` positional order is `positions, cell, side_array -> status, commitor`. Package and manifest must agree on route, names, dtype and shapes. Status is exact int64; its vocabulary and every inclusive/exclusive threshold belong in scientific metadata and boundary fixtures.

## ABI

The deployed C++ monitor supplies only `positions (N,3)` float64 CUDA, row-vector `cell (3,3)` float64 CUDA, and directed `side_array (M,2)` int64 CUDA. A `TorchPathSampling` model must return:

- `status`: a scalar tensor convertible with `.item<int>()`.
- `commitor`: a one-dimensional tensor with exactly `cv_size` float64 values.

The misspelling `commitor` is fixed on both Python and C++ sides. Do not silently rename it.

Monitor `GASCVlog.txt` rows are status followed by commitor components. Verify terminal-frame logging against the target revision; historical revisions could duplicate a terminal frame when it also landed on `cv_log_interval`.

## Historical limitations to reverify

These inherited observations do not contain a pinned source revision. Recheck them read-only on the user-designated branch (currently `GPU-Sampling-dev`) before treating any as a deployed limitation. Record branch/commit/date/source paths/dirty-state impact with the result; unavailable source leaves verification pending, not a confirmed defect.

- Different `PathSampling`/`FFSampling` C++ `process` overloads placed richer target-stage logic in an unexpected overload.
- The FFS call path treated any nonzero status as terminal and ignored its passed target stage.
- `target_stage` parsing depended on a `MetaCell` key, leaving ordinary configs at the default.
- `cv_log_interval == 0` could cause modulo by zero.
- The monitor lacked checks for atom count, species, output length, or status vocabulary.

Freeze an explicit table in the build artifact, for example `-1 = basin A`, `0 = transition`, `1 = basin B`. Validate the actual C++ behavior before using other stage codes.

## Neighbor and cell cautions

`side_array[:,0]` is the center/source and `side_array[:,1]` the neighbor/destination. GPUMD neighbor capacity is configured by `max_neighbors`; verify overflow handling in the exact target revision rather than assuming the historical absence of a safe bounds check still applies. Check duplicate-neighbor behavior in small periodic boxes. `PCVectorLB` wraps all three fractional components, which differs from partial-PBC ASE behavior. Test skewed and small cells against the exact target build when those cell conditions apply.

## State-table tests

For a model build, test one structure strictly inside each basin, one transition structure, exact lower/upper boundaries, and small perturbations on both sides. Record status and commitor from the saved/reloaded `.pt`. For deployment validation, a runtime-stopping claim, or code changes affecting that contract, also run a minimal job on the compatible target GPU-Sampling build and assert stopping step and log columns. A missing target environment must be reported as an unavailable required check; it does not erase local model tests or justify claiming deployed behavior.
