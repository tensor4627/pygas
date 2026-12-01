# pyGAS

pyGAS defines collective variables and bias potentials in PyTorch. The same package builds Python models for PyDyn and exports `.pt` and `.pt2` artifacts for GPU-Sampling.

## TorchScript and AOTInductor artifacts

Workflow v1 retains the `GASCVModel.pt` workflow and `forward(Dict[str, Tensor])` ABI. Full v2 workflows default to a `.pt`, `.pt2`, and manifest bundle. The standalone `pygas compile` command defaults to `.pt` and accepts explicit `--pt` and `--pt2` paths. Use `pygas.export.export_model_bundle` to export directly from a Python model. GPU-Sampling selects the runner from the artifact suffix.

`.pt2` packages are Linux/CUDA deployment binaries, not portable model interchange files. Generate one package per exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI and GPU compute capability. The main supported AOTI lane is PyTorch/LibTorch 2.13.0; official cu129 builds cover CUDA 12.9, while CUDA 11.8 continues to use the portable `.pt` lane because PyTorch 2.13 has no cu118 build. A mismatched `.pt2` is a hard error and never triggers silent fallback.

## Manual

Start with the [Chinese beginner guide](manual/pyGAS_User_Guide_CN.md) or the [English beginner guide](manual/pyGAS_User_Guide_EN.md) for CVs, NEP-descriptor CVs, MetaD, OPES, CV-only/Path/FFS workflows, and the graph editor.

For repository architecture, module ownership, tensor/state interfaces, workflow compilation, GPU-Sampling integration, extension recipes, test coverage, and dated validation results, see the [repository developer guide (Chinese)](manual/DEVELOPER_GUIDE_CN.md). It covers the whole repository, including legacy components and known limitations, not only the export/AOTI backend.

### Python models and PyDyn

Import scientific layers from `pygas.base`. Construct them directly or use `.from_dict(...)` where provided. A hand-written MetaD model subclasses `MetaDProcedure` or `WTMetaDProcedure` and implements `_cal_bias`. The developer guide also covers the CVOnly, Monitor, and OPES extension points. Existing `base.*`, `tools.*`, and `entrypoints.*` imports remain usable.

```python
import pygas

model = pygas.build_model("workflow.yaml", atoms=atoms)
```

`atoms` is the ASE structure in simulation order. `build_model` also accepts a graph dictionary or an existing `torch.nn.Module`. Pass a Python model or an artifact to the PyDyn plugin on a compatible sampling checkout with the `sampling` extra. For direct Python execution, pass `backend="eager"` to `pygas.integrations.pydyn.PyGASForceModel`. The default for a model object is in-memory TorchScript. See the beginner guides for setup, checkpoint compatibility, and resident execution requirements.

For GPU-Sampling, provide the selected artifact with the matching `GAScfg.yaml` and `run.in` sampling line. Use `pygas.resources.SKILLS_ROOT` to locate the bundled `pygas-check-gpumd-contract/scripts/validate_model.py` and check a representative structure. Verify native execution separately on the target GPU-Sampling build.

### Command-line workflow editor

Install pyGAS with `python -m pip install PATH_TO_WHEEL` or use an editable source checkout. Launch the visual CV workflow editor from your working directory.

```powershell
pygas gui --open
```

The wheel includes the skills, configuration writer, and model validator used by the editor. The default **work root** is `workspace/` in the launch directory for a wheel installation, or `<selected repo>/workspace` when working from a source checkout. The default **workspace** is the work root and can be set to a subdirectory. Each task includes the editable `workflow.yaml` and its readable rendering `workflow.md`. Use **Global configuration** to choose the task directories and the paths for the build script, model, `GAScfg.yaml`, and `run.in` snippet. The header keeps the selector label as **Language** in both locales and provides a persistent light/dark appearance switch.

### Runnable examples

The [AimLab examples](aimlab-tools/tests/README.md) include minimal inputs and CPU commands for graph compilation, model validation, WTMetaD reweighting, and OPES reweighting.

The [developer guide](manual/DEVELOPER_GUIDE_CN.md#extension) links to adaptable bias, CVOnly, Monitor, and OPES templates under `agents/skills/`. Choose scientific parameters for your own system before using the templates in production.


## technical

This project is based on pytorch and its C++ extension Libtorch.

Now this package can plug in GPUMD for Fast and all lifetime on GPU computation.
