# Monitor model contract

## Dual ABI

The `.pt` output dictionary remains `status` plus `commitor`. The `.pt2` positional order is `positions, cell, side_array -> status, commitor`. Package and manifest must agree on route, names, dtype and shapes. Status is exact int64; its vocabulary and every inclusive/exclusive threshold belong in scientific metadata and boundary fixtures.

## ABI

The deployed C++ monitor supplies only `positions (N,3)` float64 CUDA, row-vector `cell (3,3)` float64 CUDA, and directed `side_array (M,2)` int64 CUDA. A `TorchPathSampling` model must return:

- `status`: a scalar tensor convertible with `.item<int>()`.
- `commitor`: a one-dimensional tensor with exactly `cv_size` float64 values.

The misspelling `commitor` is fixed on both Python and C++ sides. Do not silently rename it.

Stopping-route `GASCVlog.txt` rows start with the runtime event code (`0` for
continue, `+1` for success, `-1` for failure), followed by commitor
components. The log can contain the terminal frame twice if it falls on the
regular log interval.

## Stopping rules in GPU-Sampling

The following rules are from `src/main_sampling/gas-monitor.cu`,
`gas-monitor.cuh` and `run.cu` at GPU-Sampling
[`644f53e7`](https://github.com/bigd4/GPUMD/commit/644f53e7b439968dfbd63530ad1f91c796093d8c).
Verify the actual target revision before relying on these settings.

- With `ffs_enabled: true`, the runtime checks the zero-based `ffs_cv_index`. For increasing direction, success is `cv >= ffs_target_interface` and optional failure is `cv <= ffs_fail_interface`. Reverse those comparisons for decreasing direction. `ffs_stop_on_fail` enables failure termination. The runtime tests success first.
- With `ffs_enabled` off, `target_stage <= 1` maps any nonzero model status to success. For `target_stage > 1`, a model status at or above the stage is success, a status of zero is failure, and other values continue.
- Both stopping keywords use the same event logic. Set a positive `cv_log_interval` and check the configured `cv_size`, atom identity/order, and model status meanings before deployment.

Freeze a table for both the model statuses and runtime events. The model
codes `-1 = basin A`, `0 = transition`, and `1 = basin B` would stop on
either basin under the default status rule.

## Neighbor and cell cautions

`side_array[:,0]` is the center/source and `side_array[:,1]` the neighbor/destination. GPUMD neighbor capacity is configured by `max_neighbors`; verify overflow handling in the exact target revision rather than assuming the historical absence of a safe bounds check still applies. Check duplicate-neighbor behavior in small periodic boxes. `PCVectorLB` wraps all three fractional components, which differs from partial-PBC ASE behavior. Test skewed and small cells against the exact target build when those cell conditions apply.

## State-table tests

For a model build, test one structure strictly inside each basin, one transition structure, exact lower/upper boundaries, and small perturbations on both sides. Record status and commitor from the saved/reloaded `.pt`. For deployment validation, a runtime-stopping claim, or code changes affecting that contract, also run a minimal job on the compatible target GPU-Sampling build and assert stopping step and log columns. A missing target environment must be reported as an unavailable required check; it does not erase local model tests or justify claiming deployed behavior.
