# pyGAS

This project is the python extension of Gpu Accelerated Sampling(GAS) package.

One can define flexible computation of CV-based Sampling in this package.

## TorchScript and AOTInductor artifacts

The legacy `GASCVModel.pt` workflow and `forward(Dict[str, Tensor])` ABI remain supported and unchanged. Workflow v2 can additionally call `export_model_bundle` to generate `GASCVModel.pt2` and `GASCVModel.manifest.json` beside the same `.pt`. GPU-Sampling selects the runner from the `.pt` or `.pt2` suffix; old workflow YAML, build scripts and `run.in` lines continue to use TorchScript.

`.pt2` packages are Linux/CUDA deployment binaries, not portable model interchange files. Generate one package per exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI and GPU compute capability. The main supported AOTI lane is PyTorch/LibTorch 2.13.0; official cu129 builds cover CUDA 12.9, while CUDA 11.8 continues to use the portable `.pt` lane because PyTorch 2.13 has no cu118 build. A mismatched `.pt2` is a hard error and never triggers silent fallback.

## Manual

For a beginner-oriented reference to CVs, MetaD, CV-only/Path/FFS workflows, NEP-descriptor CVs, and the graph editor, see [the Chinese guide](manual/pyGAS_User_Guide_CN.md) or [the English guide](manual/pyGAS_User_Guide_EN.md).

### computation Layers
files in /base/ are different defined CVs or Switch Functions or Bias, following pytorch, we call each of them a computation layer.

Each layer, if has parameters, have an additional Init Functions named `.from_dicts(dict)`, it receives a universial dict for grouped param. Of course, you can use default __init__ in python to define your computation layer.

Key `Settings` must be set in the universial dict to save some universial info, such as the atoms_numbers and the device and dtype used in your computation.

Each computation layer has a name in dict, the corresponding layer will find its own name to fetch parameters. So if you want to use more different objects from the same computation layers, you may create another dict which has the same `Settings`, or simply define param with default __init__.

### MetaDynamics
A MetaDynamics computation process is defined as `TorchMetaD`, one can inherit this class and simply overwrite __init__(*arg)(where you init your computation layers) and _cal_bias(pos,cell,side_array,...)(where you define your computation logic.)

### Usage and Test
Once one successfully define the model, he/she/they can keep the model by save `torch.jit.script(model)` and load it in any MD engine if it support pyGAS-Libtorch plugins. The model is named "GASCVModel.pt" in the computation input files will be loaded into the computation process and add enhanced sampling in the simulations.

simulations with MD engine need a `GAScfg.yaml` which should also be added to the input files to offer libtorch-plugins some parameters such as neighbor_list searching param in the MD engine, number of atoms and so on.

Also we have defined simple test for users to simultaneously check whether the have correct calculation such as correct CV value. use test_script_model(atom,cutoff,device,dtype) for simple check of your model.

### Command-line workflow editor

After installing pyGAS (or activating the project virtual environment), launch the visual CV workflow editor with:

```powershell
pygas gui --open
```

The editor writes each task under `workspace/<task>/`, where `workflow.yaml` is the editable canonical graph and `workflow.md` is its readable rendering. The default **work root** is `<selected repo>/workspace`, and the default **workspace** is that same directory; leave work root blank after changing repo root to use the new repository default. A workspace may instead be a subdirectory of the selected work root. Use the **Global configuration** button to choose these roots and the task-relative build-script, `.pt`, `GAScfg.yaml`, and `run.in` output paths. The header keeps the selector label as **Language** in both locales and provides a persistent light/dark appearance switch. The `.pt` path is also propagated to the generated GPUMD handoff.

### examples
we have set an example of Graphene-Diamond phase transition with MetaDynamics in /examples/build_MetaD.py, One can refer to the example and use the provided data and executable in /pre_compile to use 


## technical

This project is based on pytorch and its C++ extension Libtorch.

Now this package can plug in GPUMD for Fast and all lifetime on GPU computation.
