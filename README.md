# pyGAS

pyGAS defines collective variables and bias potentials in PyTorch. The same package builds Python models for PyDyn and exports `.pt` and `.pt2` artifacts for GPU-Sampling.

Install this project's wheel with `python -m pip install PATH_TO_WHEEL`, or run `python -m pip install -e .` in this checkout. Model construction, the `pygas` command, export, and analysis work with the standalone installation. Install PyDyn and CuPy separately when you want to run MD through `pygas.pydyn`.

## TorchScript and AOTInductor artifacts

Workflow v2 defaults to a `.pt`, `.pt2`, and manifest bundle. It also supports selecting a single backend. The standalone `pygas compile` command defaults to `.pt` and accepts explicit `--pt` and `--pt2` paths. Use `pygas.export_model_bundle` to export directly from a Python model. GPU-Sampling selects the runner from the artifact suffix.

`.pt2` packages are Linux/CUDA deployment binaries, not portable model interchange files. Generate one package per exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI and GPU compute capability. The main supported AOTI lane is PyTorch/LibTorch 2.13.0; official cu129 builds cover CUDA 12.9, while CUDA 11.8 continues to use the portable `.pt` lane because PyTorch 2.13 has no cu118 build. A mismatched `.pt2` is a hard error and never triggers silent fallback.

## Manual

Start with the [Chinese beginner guide](manual/pyGAS_User_Guide_CN.md) or the [English beginner guide](manual/pyGAS_User_Guide_EN.md) for CVs, NEP-descriptor CVs, MetaD, OPES, CV-only/Path/FFS workflows, and the graph editor.

For repository architecture, module ownership, tensor/state interfaces, workflow compilation, GPU-Sampling integration, extension recipes, test coverage, and dated validation results, see the [repository developer guide (Chinese)](manual/DEVELOPER_GUIDE_CN.md).

### Python models and PyDyn

Import model components from their defining modules, such as `pygas.base.colvar` and `pygas.base.bias`.

```python
import pygas

model = pygas.build_model("workflow.yaml", atoms=atoms)
```

`atoms` is the ASE structure in simulation order. `build_model` accepts a v2 YAML file or a graph dictionary. Pass its result or a hand-written Python model directly to `pygas.pydyn.PyGASForceModel`. Put that bias in PyDyn’s `LinearCombinationForceModel` with the physical force model and pass the same bias to `Simulation.hooks`. Python models default to in-memory TorchScript. Use `backend="eager"` to run the model directly.

Use a PyDyn build that provides force composition, simulation hooks, and component checkpoints, with Torch and CuPy on the same CUDA device. The upstream interface reference is PyDyn GitLab `main@2cbc4b8`. PyDyn can use Python dispatch or its hybrid execution plan for this bridge. Save and restore a complete step with `pygas.pydyn.save_checkpoint` and `pygas.pydyn.load_checkpoint`. [PyDyn setup, supported ensembles, and restart instructions](manual/pyGAS_User_Guide_EN.md#pydyn)

For GPU-Sampling, provide the selected artifact with the matching `GAScfg.yaml` and `run.in` sampling line. Use `pygas.resources.SKILLS_ROOT` to locate the bundled `pygas-check-gpumd-contract/scripts/validate_model.py` and check a representative structure. Verify native execution separately on the target GPU-Sampling build.

### Command-line workflow editor

Launch the visual CV workflow editor from your working directory.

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
