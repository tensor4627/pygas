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

Use the same `OPES_STATE.pt` schema for both backends. For requested dual-backend continuation or changes affecting that contract, prove `.pt -> checkpoint -> .pt2` continuation and the reverse direction; state tensors, deposition step, rollback flag, status, and restart step are exact-match fields. For v1 or explicitly TorchScript-only restart work, validate same-backend deterministic continuation. V2 full workflows still default to both formats and applicable parity checks. A `.pt2` toolchain mismatch is a hard error for that route, never a fallback; finish independent `.pt` work but do not declare a requested dual-format delivery complete.

Use the independent OPES route for new work. Never present the legacy append-only OPESGaussianBias under GASMD or MetaD as equivalent to PLUMED.

Read references/opes-contract.md before building or validating a model. Also read references/plumed-validation.md for every PLUMED comparison or scientific equivalence claim.

## 1. Record scientific choices

Record the choices relevant to the requested stage: ordered CV definitions, atom groups/order, units, periodic bounds, temperature, barrier, bias factor, pace, fixed versus adaptive sigma, sigma minimum, compression threshold, kernel cutoff, recursive merging, neighbor cutoff/capacity, FES grid, and flooding basin/transition regions. Do not silently invent choices that change scientific meaning. Resolve build choices before model construction and analysis choices before analysis; an unused FES grid or flooding region must not block an unrelated model build.

OPES energies are eV in pyGAS and GPU-Sampling. Convert PLUMED or LAMMPS energies explicitly. Select mode EXPLORE for OPES_METAD_EXPLORE; do not emulate it by editing METAD weights.

## 2. Build the model

Subclass OPESProcedure and implement _cal_cv(pos, cell, side_array) with a fixed ordered vector. Configure Settings.cv_size and OPES. Equal periodic_min and periodic_max values mean non-periodic. sigma: ADAPTIVE enables PLUMED-style adaptive width.

For flooding, override _cal_excluded_region, _cal_status, and _cal_committor. Unit-test transition and basin boundaries before runtime stopping.

Use assets/build_alanine_phi_psi_opes.py for the canonical 22-atom alanine phi or psi example. Its Python indices and matching one-based PLUMED indices are recorded in the generated manifest.

## 3. Save, reload, and validate

Save the build source next to the pt file, reload the saved model, call initialize_state(capacity), and run agents/skills/pygas-check-gpumd-contract/scripts/validate_model.py with --mode opes, the representative structure, cutoff, CV size, and kernel capacity.

Require finite bias, forces, virial, and all v1 OPES state and diagnostic outputs. The validator crosses the first-update boundary; loading alone is insufficient.

## 4. Create a requested GPU-Sampling handoff

Use pygas-manage-workspace with --mode opes, or use agents/skills/pygas-check-gpumd-contract/scripts/write_gascfg.py with --mode opes.

The run line must be OPES model.pt GAScfg.yaml [OPES_STATE.pt]. Never use GASMD or MetaD for the new implementation. Preserve OPES_COLVAR, OPES_KERNELS, OPES_STATE.pt and its same-step atomic file in results. Builds with exact deposition-step restart write the atomic file at the configured state path with `.xyz` appended.

## 5. Validate runtime and restart contracts

For requested runtime/restart validation, deployment-readiness claims, or implementation changes affecting those contracts, use the exact GPU-Sampling revision selected for the target with compatible CUDA and LibTorch. Inspect its source read-only and record its branch, commit, date, relevant paths, and dirty-worktree impact. Build and test in an authorized calculation or isolated development directory. Run a CUDA smoke test, then split an identical deterministic job at a checkpoint for restart validation. Compare uninterrupted and restarted state tensors, next-step bias, force, zed, neff, work, compressed-kernel count, and terminal step. Treat kernel-capacity exhaustion and neighbor overflow as hard failures. Mark target verification blocked if the required environment is unavailable and complete independent checks and deliverables.

Online MPI multiple walkers and PLUMED experimental kernel NLIST are not in the v1 ABI. Use independent replicas and aggregate offline; report this limitation.

## 6. Perform requested reweighting or flooding analysis

Use pygas opes-reweight OPES_COLVAR fes.yaml. Record temperature, CV columns, bins, bounds, periodicity, and extra-bias columns. Weight with exp(beta times total instantaneous bias); never use rct or zed as a time-dependent offset.

Use pygas opes-flooding for acceleration factors and first-passage summaries. In `flooding.yaml`, `time_step` is the physical time per MD step, not the OPES log interval; integration follows the actual `step` column. Report successful and total trajectories, biased and unbiased first-passage times, acceleration factors, uncertainty, transition-region bias audit, and flooding-barrier validity.

## 7. Validate requested PLUMED comparisons or equivalence claims

For a PLUMED comparison or scientific equivalence claim, follow [references/plumed-validation.md](references/plumed-validation.md): first verify CV sign, periodic convention, atom order, and units on frozen structures, then run a deterministic update-sequence test and a matched molecular test. Changes to OPES update semantics require the applicable local external-reference regression; a narrower deterministic claim must be labeled as such and does not establish molecular/FES equivalence. For independent long trajectories compare reweighted FES coverage, ESS, aligned overlap RMSE and MAE, basin free-energy differences, probability divergence, block convergence, compressed-kernel growth, and timing. Framewise trajectory equality is not expected after chaotic dynamics.

Keep raw engine outputs in results, plots and tables in analysis, and all task-specific files inside workspace/task. Return the requested artifacts/outputs, source, configuration and commands where applicable, scientific choices, checked revisions, and separate passed/failed/blocked/not_run results. Complete all requested stages; list required unresolved checks without claiming deployment, restart or scientific equivalence beyond the evidence.
