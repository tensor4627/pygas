---
name: pygas-opes
description: Build, validate, run, restart, reweight, and compare PLUMED-style OPES as compatible `.pt` and fixed-capacity `.pt2` artifacts. Use for OPES modes, flooding, compressed state, exact checkpoints, diagnostics, or PLUMED audits.
---

# Build and validate pyGAS OPES

## Scope and prerequisites

Select the stages needed for the requested deliverable: model build/contract validation, GPUMD handoff, runtime/restart validation, analysis, or PLUMED comparison. A model-only or offline task does not automatically start MD, require new trajectories, or run a PLUMED molecular comparison. Run relevant local tests for implementation changes; changes affecting CUDA execution, exact state/restart, or scientific update semantics retain the corresponding GPU, deterministic restart, and external-reference checks before claiming those contracts.

Check the requested checkout/revision for `pygas.base.opes.OPESProcedure`, the OPES validator/config modes, and, for dual-format work, `pygas.export.export_model_bundle`. Record implementation/state-schema revision and target capabilities; a branch name does not establish compatibility. Preserve the user's checkout and report an unavailable required route without stopping independent authorized work.

Reuse scientific choices already specified in the task, source/configuration, or prior user authorization and record their source. Ask only for missing choices that affect the requested scientific meaning. Review template choices, preserve supported values, and replace unrelated examples before production use; label illustrative values for a user-delegated demonstration.

## Dual artifact and exact state

When AOTI is included in the requested formats, workflow v2 exports OPES as a fixed-capacity, mask-driven tensor state transition. Exported branching and slicing must not use `.item()`; recursive merge uses tensor control flow, and capacity failure rolls back to the last consistent state. Full v2 workflows default to the unchanged `.pt` plus `.pt2` and manifest; generate only the explicitly selected formats for a single-format task. The AOTI ABI carries the same eight exact-state tensors and diagnostics as TorchScript.

Use the same GPU-Sampling checkpoint format for both backends. For requested dual-backend continuation or a change to the restart contract, test `.pt -> checkpoint -> .pt2` and the reverse direction. Require exact deposition steps, rollback flags, status, and restart indices. Compare floating-point state, forces, and atom positions at the recorded numerical tolerance. For explicitly TorchScript-only restart work, validate same-backend deterministic continuation.

Use the independent OPES route for new work. Never present the legacy append-only OPESGaussianBias under GASMD or MetaD as equivalent to PLUMED.

Read references/opes-contract.md before building or validating a model. Also read references/plumed-validation.md for every PLUMED comparison or scientific equivalence claim.

## 1. Record scientific choices

Record the choices relevant to the requested stage: ordered CV definitions, atom groups/order, units, periodic bounds, temperature, barrier, bias factor, pace, fixed versus adaptive sigma, sigma minimum, compression threshold, kernel cutoff, recursive merging, neighbor cutoff/capacity, FES grid, and flooding basin/transition regions. Do not silently invent choices that change scientific meaning. Resolve build choices before model construction and analysis choices before analysis; an unused FES grid or flooding region must not block an unrelated model build.

OPES energies are eV in pyGAS and GPU-Sampling. Convert PLUMED or LAMMPS energies explicitly. Select mode EXPLORE for OPES_METAD_EXPLORE; do not emulate it by editing METAD weights.

## 2. Build the model

Subclass OPESProcedure and implement _cal_cv(pos, cell, side_array) with a fixed ordered vector. Configure Settings.cv_size and OPES. Equal periodic_min and periodic_max values mean non-periodic. sigma: ADAPTIVE enables PLUMED-style adaptive width.

For flooding, override _cal_excluded_region, _cal_status, and _cal_committor. Unit-test transition and basin boundaries before runtime stopping.

Use [assets/build_alanine_phi_psi_opes.py](assets/build_alanine_phi_psi_opes.py) for the canonical 22-atom alanine example. It defines two ordered torsions, phi and psi. The generated metadata records their Python and one-based PLUMED indices. The script defaults to TorchScript and accepts `--formats dual` for the matching CUDA/AOTI toolchain.

## 3. Save, reload, and validate

Save the build source beside the selected artifacts. Run the [artifact validator](../pygas-check-gpumd-contract/scripts/validate_model.py) with `--mode opes`, the representative structure, cutoff, CV size, and kernel capacity. For `.pt2`, pass `--device cuda` on a matching host and use the kernel capacity from the artifact manifest.

Require finite bias, forces, virial, and all v1 OPES state and diagnostic outputs. The validator crosses the first-update boundary; loading alone is insufficient.

## 4. Create a requested GPU-Sampling handoff

Use pygas-manage-workspace with --mode opes, or use agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py with --mode opes.

The run line is `OPES MODEL GAScfg.yaml [OPES_STATE.pt]`. Set `MODEL` to the selected `.pt` or `.pt2` path. Keep `OPES_COLVAR`, `OPES_KERNELS`, and the same-step restart pair in `results/`. For format 2, the pair is normally `OPES_STATE.pt` and `OPES_STATE.pt.xyz`. A custom checkpoint path also appends `.xyz` to the entire path for its atomic file. For a new restart directory, copy the matching atomic file to `model.xyz` and put a working copy of the binary checkpoint in the OPES run line. GPU-Sampling updates that binary path and its companion during the new run.

For format 2, `opes_state_interval` controls periodic writes independently of `dump_restart`. With interval zero, the runtime still writes the pair at segment end or a configured status stop. See the [restart contract](references/opes-contract.md#output-files) for older checkpoints and interrupted writes.

## 5. Validate runtime and restart contracts

For requested runtime/restart validation, deployment-readiness claims, or implementation changes affecting those contracts, use the exact GPU-Sampling revision selected for the target with compatible CUDA and LibTorch. Inspect its source read-only and record its branch, commit, date, relevant paths, and dirty-worktree impact. Build and test in an authorized calculation or isolated development directory. Run a CUDA smoke test, then split an identical deterministic job at a checkpoint for restart validation. Compare uninterrupted and restarted state tensors, next-step bias, force, zed, neff, work, compressed-kernel count, and terminal step. Treat kernel-capacity exhaustion and neighbor overflow as hard failures. Mark target verification blocked if the required environment is unavailable and complete independent checks and deliverables.

Online MPI multiple walkers and PLUMED experimental kernel NLIST are not in the v1 ABI. Use independent replicas and aggregate offline; report this limitation.

## 6. Perform requested reweighting or flooding analysis

Use pygas opes-reweight OPES_COLVAR fes.yaml. Record temperature, CV columns, bins, bounds, periodicity, and extra-bias columns. Weight with exp(beta times total instantaneous bias); never use rct or zed as a time-dependent offset.

Use `pygas opes-flooding OPES_COLVAR --config flooding.yaml` for acceleration factors and first-passage summaries. In `flooding.yaml`, `time_step` is the physical time per MD step. Integration follows the actual `step` column. Set `opes_stop_status` to the intended terminal status when other basins also have nonzero status, and use that same event code in analysis. Report successful and total trajectories, biased and unbiased first-passage times, acceleration factors, uncertainty, transition-region bias audit, and flooding-barrier validity.

## 7. Validate requested PLUMED comparisons or equivalence claims

For a PLUMED comparison or scientific equivalence claim, follow [references/plumed-validation.md](references/plumed-validation.md): first verify CV sign, periodic convention, atom order, and units on frozen structures, then run a deterministic update-sequence test and a matched molecular test. Changes to OPES update semantics require the applicable local external-reference regression; a narrower deterministic claim must be labeled as such and does not establish molecular/FES equivalence. For independent long trajectories compare reweighted FES coverage, ESS, aligned overlap RMSE and MAE, basin free-energy differences, probability divergence, block convergence, compressed-kernel growth, and timing. Framewise trajectory equality is not expected after chaotic dynamics.

Keep raw engine outputs in results, plots and tables in analysis, and all task-specific files inside workspace/task. Return the requested artifacts/outputs, source, configuration and commands where applicable, scientific choices, checked revisions, and separate passed/failed/blocked/not_run results. Complete all requested stages; list required unresolved checks without claiming deployment, restart or scientific equivalence beyond the evidence.
