---
name: pygas-manage-workspace
description: Create and inspect gitignored, per-system pyGAS task workspaces with isolated model, GPUMD configuration, run snippet, raw-result, and analysis directories. Use when starting a new simulation task, arranging `.pt`/`GAScfg.yaml` artifacts, handing a task to GPUMD, or locating `GASCVlog.txt`, `GASGaussian.txt`, trajectories, and free-energy analysis outputs.
---

# Manage a pyGAS Task Workspace

Keep calculation artifacts out of the repository tree by using `workspace/<task>/`. Read the task's `task.yaml` before building, running, or analysing it.

## Create a task

Run:

```text
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py init TASK --structure STRUCTURE --workspace workspace --mode bias|cvonly|path|ffs|opes --cv-size D --neighbor-rc RC --max-neighbors K [--model MODEL.pt] [--build-script BUILD.py] [--gaussian GASGaussian.txt]
```

The command copies provided inputs and model into an ignored task directory, writes `simulation/GAScfg.yaml`, puts the mode-correct GPUMD line in `results/run.in.snippet`, and records all choices in `task.yaml`. Build scripts must save their final model to `simulation/GASCVModel.pt` if no `--model` is supplied.

Use scientific values for `D`, `RC`, and `K`; the script only validates their positivity. `K` needs a measured neighbour-list safety margin. Do not use `--force` unless replacing the generated metadata/configuration is intended.

## Gate and run

Run `$pygas-check-gpumd-contract` on `simulation/GASCVModel.pt` and `input/<structure>` before GPUMD. It must successfully reload and forward the serialized model; a build script completing is not enough.

Run GPUMD in `results/` and integrate `run.in.snippet` with the physical potential, integrator, and thermostat lines for the exact GPUMD build. Keep `GASCVlog*.txt`, `GASGaussian.txt`, trajectory files, and for OPES the paired `OPES_STATE.pt` plus `restart.xyz` in `results/`.

## Analyse and inspect

Run `status TASK --workspace workspace` to report missing handoff artifacts and discover raw/analysis output files.

Use `$pygas-analyze-trajectory` with outputs under `analysis/`, including `--plot analysis/cv-time.png`, for an offline CV-time trace. Use `$pygas-reweight-metad` for WTMetaD hills/FES reconstruction. Use `$pygas-opes` plus `pygas opes-reweight` or `pygas opes-flooding` for OPES outputs. Keep configurations, reconstructed data, summaries, and figures in `analysis/`. The CV-log convergence script only applies to one-dimensional WTMetaD logs with compatible storage intervals.
