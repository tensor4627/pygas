---
name: pygas-manage-workspace
description: Create and inspect gitignored pyGAS task workspaces containing `.pt`/`.pt2` bundles, manifests, GPUMD configuration, raw results, and analysis. Use for new simulations, deployment handoffs, reproduction records, or locating outputs.
---

# Manage a pyGAS Task Workspace

## Bundle layout

New task metadata is workflow v2 and records `artifact_formats`, `deployment_backend`, `.pt2`, and manifest paths. New v2 builds default to both TorchScript and AOTI artifacts; preserve that requested bundle through handoff. If the supplied artifact is only an old `.pt`, retain TorchScript deployment rather than silently switching it. A selected `.pt2` must pass its own deployment checks; never substitute `.pt` after an AOTI failure. Keep all bundle files together; write `reproduction.json` and requested backend comparisons under `analysis/`, while raw simulation outputs remain in `results/`.

Keep calculation artifacts out of tracked source directories by using gitignored `workspace/<task>/`. Read an existing task's `task.yaml` before building, running, or analysing it. Apply only the requested stage: initialization and status inspection do not authorize a GPUMD run or require finished simulation/analysis outputs.

## Create a task

Run from the repository root for a source checkout. For a wheel installation, run from a writable work directory and use the absolute path to the bundled script. Resolve task input and output paths before changing directories.

```text
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py init TASK --structure STRUCTURE --workspace workspace --mode bias|cvonly|path|ffs|opes --cv-size D --neighbor-rc RC --max-neighbors K [--model MODEL] [--build-script BUILD.py]
```

The command copies provided inputs and models into the task directory, writes `simulation/GAScfg.yaml` and `results/run.in.snippet`, and records the layout in `task.yaml`. The snippet is relative to `results/`. `--model` accepts a `.pt`, `.pt2`, or manifest. Use `--artifact-formats` and `--deployment-backend` to select the bundle and the artifact in the run line. To initialize a single-format task, set both flags to `torchscript` or both to `aoti`. For Gaussian-history input, add `--gaussian GASGaussian.txt`. For an OPES restart, pass `--opes-restart` and copy the matching atomic state and a working copy of the checkpoint into the run directory.

The helper uses the names `GASCVModel.pt`, `GASCVModel.pt2`, and `GASCVModel.manifest.json` under `simulation/`. If you build after initialization, write the selected artifact or artifacts there. For an existing AOTI bundle, check that the copied manifest's artifact paths resolve to the copied files. The helper copies the manifest unchanged. For a bundle that uses different filenames, keep the original related files together in `simulation/` and update the task paths and snippet accordingly. Validate the exact files referenced by the run line.

Use scientific values for `D`, `RC`, and `K`; the script only validates their positivity. `K` needs a measured neighbour-list safety margin. Reuse choices from the user's instructions or existing task metadata and record their source; ask only for missing choices that change scientific meaning. Use `--force` only for an authorized replacement of the affected existing task files; the flag does not supply that authorization. A new task name can avoid a collision when it still satisfies the request.

## Gate and run

Before an authorized GPUMD run or a completed deployment handoff, run `$pygas-check-gpumd-contract` on the serialized artifact selected by `task.yaml` and `input/<structure>`. Validate all requested bundle artifacts at their applicable stages; successful build-script completion is not enough. An initialization-only draft may record these gates as `not_run`, with its next required stage explicit.

When execution is included in the user's authorized task, run GPUMD in `results/` and integrate `run.in.snippet` with the physical potential, integrator, and thermostat lines for the exact GPUMD build. Retain the target-GPU smoke and exact-restart gates required for the selected route before claiming production readiness. Keep `GASCVlog*.txt`, `GASGaussian.txt`, trajectory files, and for OPES the paired OPES state and full-step atomic file (`OPES_STATE.pt.xyz` on exact deposition-step builds, or same-step `restart.xyz` on earlier builds) in `results/`. Preparation-only requests stop at their requested artifacts and report execution as `not_run`.

## Analyse and inspect

Run `python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py status TASK --workspace workspace` with the same workspace path used at creation. It reports known paths, Gaussian/CV log presence, and analysis files. Check the selected format in `task.yaml` when interpreting its file flags. The helper also reports the default TorchScript path for an AOTI-only task. Check OPES logs and the paired checkpoint files directly in `results/`.

For requested analysis, use `$pygas-analyze-trajectory` with outputs under `analysis/`, including `--plot analysis/cv-time.png`, for an offline CV-time trace. Use `$pygas-reweight-metad` for WTMetaD hills/FES reconstruction. Use `$pygas-opes` plus `pygas opes-reweight` or `pygas opes-flooding` for OPES outputs. Keep configurations, reconstructed data, summaries, and figures in `analysis/`. The CV-log convergence script only applies to one-dimensional WTMetaD logs with compatible storage intervals. Report completed, failed, pending, and unrun stages without treating unavailable later-stage evidence as a reason to leave the requested stage unfinished.
