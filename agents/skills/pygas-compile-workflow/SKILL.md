---
name: pygas-compile-workflow
description: Compile a saved pyGAS graph YAML into selected TorchScript or AOTI artifacts on the current node. Use for pygas compile and compilation-only requests; deployment validation and job submission are separate steps.
---

# Compile a saved pyGAS graph

Use `pygas compile` from the installed source checkout; its implementation is `tools.compile_workflow.compile_workflow(...)`. Preserve the user's requested formats and paths. Full sampling orchestration belongs to `$pygas-workflow`.

## Inputs and command

Run in the task's compilation directory on the already allocated node:

```text
pygas compile CV.yaml
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --device cpu
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --pt2 fast.pt2 --device cuda:0
```

- Omitted `-m/-c` mean calling-directory `model.xyz/GAScfg.yaml`. CLI relative paths use that directory.
- No output flag means only calling-directory `GASCVModel.pt`. Explicit `--pt/--pt2` select exactly those formats and paths; do not infer formats from saved GUI settings. `.pt`-only builds retain the graph device unless overridden; `--pt2` defaults to CUDA, with `--device` selecting the allocated device. This deployment binding is recorded alongside `original_device_expr`; it does not change CV science.
- Graph dependencies are relative to the YAML directory. Carry `EnvSim` references. Dynamic `EnvSim.ref_path` requires explicit `settings.dependencies` or compilation fails; users must also completely declare hidden file reads in other arbitrary expressions.
- Preserve atom order. Structure N and graph CV dimension must match GAScfg. Explicit cutoff, max_neighbors, max_cv_nums or OPES capacity conflicting with GAScfg is an error. In v1, `history_size` is an example size. In v2 without explicit max_cv_nums, it is a capacity alias and must match GAScfg.
- Keep external float64 ABI and declared internal float32 choices. Preserve CV definitions, groups, units, periodicity and reducers.

## Compilation boundaries

`--pt2` requires the project's current Linux/CUDA/PyTorch 2.13.0 stack and matching target CUDA, C++ ABI and GPU compute capability. Keep the paired manifest. Stateful MetaD caches/neighbor lists/grids are TorchScript-only and reject AOTI; do not fall back.

The command writes selected artifacts, each matching-stem manifest, and `<primary-stem>.build.py` plus `<primary-stem>.compile.json` beside the primary output (`pt2` if selected, otherwise `pt`). Existing outputs require explicit `--overwrite`; do not compile concurrently to the same paths. The saved source contains the complete rendered class and export entry point and may be rerun with unchanged hashed inputs and pyGAS implementation. `pygas_*` source entries include required base/compiler/renderer/catalog files; recompile from YAML after changing inputs, dependencies or project implementation.

Do not rewrite input YAML/GAScfg or invoke SSH, a scheduler, MD, or an external deployment validator as part of compilation. Return artifact/source/report paths and the exporter result. For a separately requested GPUMD handoff, use `$pygas-check-gpumd-contract` after compilation; humans can run each step independently.

## Portable graph exchange

**Download full YAML** exports the complete graph; **Import local YAML** restores a downloaded file. These pure exchange actions preserve v1/v2, settings, node parameters, edge order and metadata without creating tasks or models. Existing server-path Load/Save/Generate/Build actions remain separate.

See the [beginner guide](../../../manual/pyGAS_User_Guide_EN.md#54-compile-yaml-on-the-current-node) for flags and outputs and the [developer guide](../../../manual/DEVELOPER_GUIDE_CN.md#workflow) for API boundaries.
