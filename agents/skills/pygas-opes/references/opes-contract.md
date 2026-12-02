# OPES state and GPU-Sampling contract

## AOTI state transition

The `.pt2` input contains positions/cell/edges, scalar `opes_step`, and the eight v1 state tensors. Outputs begin with updated state in the same order, followed by CV, bias, force, virial and diagnostics. Kernel arrays have fixed manifest capacity; `nker` is an active mask count. Deposition, merge, recursive merge and rollback are tensor conditions. A capacity failure must return the unchanged last-consistent state except for the failure flag.

`OPES_STATE.pt` remains backend-neutral. For dual-backend continuation delivery/claims or changes affecting that contract, cross-restart tests must cover both directions and compare all state tensors, next step, current bias/force, zed, neff, work, nker and termination status. Explicit TorchScript-only restart work still requires same-backend deterministic replay. Keep the dual-format v2 default; do not silently reduce its requested validation. The AOTI package capacity is static; a larger-capacity restart requires rebuilding the package, while TorchScript retains its established dynamic expansion behavior.

## Scientific semantics

`OPESProcedure` follows the PLUMED `OPES_METAD` / `OPES_METAD_EXPLORE`
update order and uses eV, K, and native CV units.  The current bias is

`V(s) = kBT * bias_prefactor * log(P(s) / Z + epsilon)`.

METAD uses `bias_prefactor = 1 - 1/gamma` and reweighted kernel heights;
EXPLORE uses `bias_prefactor = gamma - 1` and unweighted kernels.  Both use
truncated diagonal Gaussians, PLUMED-style moment-preserving kernel merging,
optional recursive merging, effective-sample-size bandwidth rescaling,
mixed periodic/non-periodic CV components, adaptive sigma, Z normalization,
extra-bias reweighting hooks, excluded deposition regions, and accumulated
work when `calc_work` is explicitly enabled (PLUMED-compatible default: off).
`rct` and `zed` are diagnostics and must not be used as reweighting
offsets.

`_cal_extra_bias` reports an additional bias that is already applied to the
dynamics by another mechanism, matching PLUMED's `EXTRA_BIAS` weighting
semantics.  OPES includes that scalar in kernel/reweighting log weights but
does not apply its force.  Never define a wall only in this hook.

The older `OPESGaussianBias` and `OPESPDGaussianBias` are append-only KDE
approximations.  They remain source-compatible and are also exposed as
`LegacyOPESGaussianBias` / `LegacyOPESPDGaussianBias`; never label their
GASMD results as PLUMED-equivalent OPES.

## Independent dictionary ABI

Run with:

`OPES MODEL GAScfg.yaml [OPES_STATE.pt]`, where `MODEL` is the selected `.pt` or `.pt2` artifact.

When the optional checkpoint argument is present, it overrides
`opes_state_path`: GPU-Sampling loads that file and writes subsequent exact
checkpoints back to the same path. Copy the source checkpoint first if it
must remain immutable.

The runtime passes positions, cell, directed neighbor indices, `opes_step`,
and these exact-state tensors:

- `opes_kernel_centers[capacity,D]`
- `opes_kernel_sigmas[capacity,D]`
- `opes_kernel_heights[capacity]`
- `opes_state_scalars[14]`
- `opes_sigma0[D]`, `opes_av_cv[D]`, `opes_av_m2[D]`
- `opes_state_metadata[18+4D]`, covering every option that changes state
  evolution plus sigma and periodic vectors

The model returns the updated state plus `cv_now`, scalar `bias`,
`forces[N,3]`, flat `virial[9]`, `opes_extra_bias`, and OPES diagnostics.
State scalar index 13
is the ABI version (currently 1).  On kernel-capacity exhaustion, the model
rolls back the attempted update and C++ preserves the last paired OPES/atomic
checkpoint rather than overwriting it from a half-step MD state.  Increase
`opes_max_kernels` and resume from that matching pair; the runtime pads the
three capacity tensors when the new capacity is larger.

## Output files

- `OPES_COLVAR`: headered step, bias, CV, force, extra bias, rct, zed, neff, nker, work,
  excluded/status, deposition/merge, logweight, and probability columns.
- `OPES_KERNELS`: headered deposited (pre-compression) center, sigma, height,
  logweight, merge count, and compressed kernel count.
- `OPES_STATE.pt`: binary checkpoint containing compressed kernels, adaptive
  and normalization statistics, compatibility metadata, and the next MD step.
  Format 2 also stores the evaluated bias energy, per-atom forces, and virial
  from the completed step, plus its geometry, index and status.
- `OPES_STATE.pt.xyz`: the format-2 atomic state at that same completed step.
  With a custom state path, append `.xyz` to the full path.

Format 2 is present in GPU-Sampling at commit
[`644f53e7`](https://github.com/bigd4/GPUMD/commit/644f53e7b439968dfbd63530ad1f91c796093d8c).
The runtime writes the restart pair at the configured global interval, at
segment end, and at a configured status stop. Set `opes_state_interval: 0`
to select segment-end and status-stop writes only. Ordinary `dump_restart`
has its own interval. To resume, copy the companion file to `model.xyz` and
pass the paired binary state in the OPES line. The runtime checks matching
positions and cell. Preserve atom order, velocities, and any independently
saved integrator/ensemble state. The pair describes one classical atomic
configuration.

At a deposition step the evaluated force uses the pre-deposition kernels.
Format 2 restores those contributions on the first pre-integration force
call while keeping the updated kernels for the next step. If replacement of
the pair is interrupted and the current atom file is missing or mismatched,
recover the previous atomic file from `<state-path>.xyz.previous` when it
matches the binary state. Copy recoverable inputs before restarting.
Old builds paired periodic checkpoints with same-step `dump_restart`. A
legacy checkpoint without the applied force is read with a warning by format-2
builds. It recomputes the initial bias from its saved kernels, which can change
a trajectory split immediately after deposition.

Compare uninterrupted and split jobs both at a deposition step and between
depositions. Check the first resumed step and final outputs. For a requested
backend switch, verify both directions.

## Flooding

Override `_cal_excluded_region(cv)` so it is nonzero in the transition region;
override `_cal_status(cv)` and `_cal_committor(cv)` for source/target basins.
Set `opes_stop_on_status: true` in GAScfg after auditing basin boundaries.
Select `opes_stop_status` for the target state if other states have nonzero
codes. A value of `0` stops on any nonzero status. Retain the checkpoint and
matching atomic state at the stop.

For kinetics, the transition-state region must remain bias-free, the flooding
barrier must remain below the effective physical barrier, and multiple
independent first-passage trajectories are required.  The acceleration factor
uses the time average of `exp(beta * total instantaneous bias)` up to first
passage.
