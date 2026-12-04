# pyGAS workflow map

## Workflow graph and deployment

- A version-2 build first stages and checks the selected models. It then installs the output files and publishes the manifest last. `deployment_backend` selects the artifact for the run line. The manifest declares that backend and its matching `.pt` or `.pt2` file.
- For a TorchScript deployment, use a GPU-Sampling executable and LibTorch built for the selected CUDA stack and verify that they can load the actual `.pt`. The current AOTI loader uses PyTorch/LibTorch 2.13.0; CUDA 12.9 is a tested example.
- Python AOTI execution checks the complete PyTorch version string recorded in the manifest, including its build suffix. GPU-Sampling checks the LibTorch base version. Both require matching CUDA major/minor, C++ ABI, GPU compute capability, and shape/capacity constraints.

## Independent graph compilation and exchange

Use `$pygas-compile-workflow` for `pygas compile CV.yaml`. It accepts complete MetaD/bias, CV-only, and OPES graphs. The command reads calling-directory `model.xyz` and `GAScfg.yaml` unless `-m/-c` override them. No output flag selects `GASCVModel.pt`, while explicit `--pt/--pt2` select formats and exact paths. Graph references are relative to the YAML directory. Compilation records effective capacities and dependencies and reloads the saved artifacts for self-checks. Use the separate handoff skills below to validate a deployment.

The GUI's **Download full YAML** and **Import local YAML** actions exchange the complete version-2 graph, parameters, edge order and metadata. Carry referenced files separately. **Save workflow** writes the YAML, Markdown and build script into the task workspace. **Build and validate model bundle** builds the selected artifacts and checks the model. Use `max_cv_nums` to declare MetaD history capacity.

## Python objects and PyDyn

`pygas.build_model(workflow, atoms=atoms)` binds a trusted version-2 graph to the supplied ASE structure and returns a live PyTorch model. Pass an existing `nn.Module` directly to `PyGASForceModel`. Install pyGAS from the project's verified source checkout or wheel. For joint MD, separately install PyDyn with force composition, simulation hooks and component checkpoints in the same working CuPy/PyTorch CUDA environment. The interface reference is GitLab upstream `main@2cbc4b8`. [PyDyn source and setup](https://gitlab.com/bigd4/pydyn/-/tree/2cbc4b81117088bd4981a36db5fe0927cf76d487)

1. Create `pygas.runtime.SamplingConfig` with the ordered atomic numbers, CV size, cutoff, and measured neighbor capacity. Set a positive `deposit_interval` for `metad` and `wtmetad`. For `opes`, set the kernel capacity and define the deposition pace on the model.
2. Pass the model and config to `pygas.pydyn.PyGASForceModel` with the PyDyn neighbor list. Python objects default to in-memory TorchScript. Set `backend="eager"` to run the ordinary Python module directly. A saved `.pt`, `.pt2`, or manifest selects its own backend. If you specify `backend`, match the artifact.
3. Build `LinearCombinationForceModel({"physical": physical, "bias": bias})` with the physical force model and the bias. Pass `ForceEvaluator.from_model(combined)` to the ensemble and register the same bias instance in `Simulation(..., hooks=[bias])`. PyDyn combines the forces and pyGAS publishes the sampling state and force packet at completed MD steps. Import both composition classes from `pydyn.forces`.

For native resident sampling, verify that `pydyn.dynamics.resident_api.RESIDENT_API_VERSION` is `1` and that the host provides native extensions for the selected PyTorch/CUDA environment and the candidate-neighbour NEP interface. Use one NEP provider with `neighbor_backend="pydyn"` and one `static` `pairs_v1` TorchScript bias, both at unit weight. Bind them with `pydyn.neighbors.SharedNeighborList.bind({"physical": physical, "bias": bias})` before initialization. Use an unmodified force and diagnostic route and leave `retain_component_energy` and `debug_neighbor_checks` disabled. Call `sim.prepare(backend="device")` and record the report's `execution_type` and `native_fragments`. The entry `Original pyGAS TorchScript forward/backward (dynamic pairs)` identifies the native sampling fragment. On older hosts or with unsupported models, sampling runs through the Python lifecycle.

Use `pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` to save a single `.pt` checkpoint with the full-step MD and bias states and the saved bias-force packet. Before initialization, restore it through `pygas.pydyn.load_checkpoint(sim, path, physical_id=...)` into a fresh matching simulation with `initializer=[]`, the same physical model identity and force weights, and a new log directory. Prepare the restored simulation with the same execution path when checking bitwise continuation. Restore a legacy `pydyn-pygas-pair-v1` JSON manifest with its original matching PyDyn/pyGAS loader and companion files.

## Shared invariants

- Use the GPU-Sampling revision selected for the deployment target as the read-only interface reference. Record its commit, inspection date, and dirty-worktree impact. Check the deployed runtime separately. The sampling ABI supplies Cartesian positions in Angstrom, a row-vector `3 x 3` cell, a directed `M x 2` neighbor index tensor, and float64 CUDA tensors.
- The neighbor cutoff in `GAScfg.yaml` must cover every distance-dependent CV cutoff. Preserve atom order and chemical types used when the model was built.
- Bias models return `cv_now`, scalar `bias`, `N x 3` `forces`, and nine-component `virial`.
- Monitor models receive only `positions`, `cell`, and `side_array`; they return scalar integer-like `status` and one-dimensional `commitor`.
- `GASGaussian.txt` rows are `bias cv0 ... cvD`; `GASCVlog.txt` differs by route and must not be parsed by position without knowing the route.

## Route A: biased sampling

`structure + CV definition + bias parameters -> build source -> selected artifacts -> contract validation -> GAScfg.yaml + run.in -> GASGaussian.txt / GASCVlog.txt`

Use `WTMetaDProcedure` when any selected bias consumes `bias_traj`. In the current Python API, ordinary Gaussian MetaD also exposes the three-argument bias signature, so generated models commonly use `WTMetaDProcedure` even though only WTMetaD uses the history bias values.

For an umbrella centered at `c`, set `FlexibleWallBias` arguments `lowerbound` and `upbound` to `c`, `lowerk` and `upk` to `k`, and all step and growth values to zero. The energy is `0.5*k*(s-c)^2` with `k` in eV per squared CV unit.

## Route B: path sampling and FFS

`structure + committor CV + basin/stage rules -> TorchPathSampling build source -> selected artifacts -> model validation -> GAScfg.yaml + PathSampling/FFSampling line -> event/commitor log + restart.xyz`

Check the target's status and interface rules using the [monitor contract](../../pygas-build-monitor-model/references/monitor-contract.md). For observation without stopping, use a CV-only model and a GPU-Sampling build that supports the `Monitor` keyword.

## Route C: offline trajectory annotation

`trajectory + saved artifact + cutoff -> per-frame side_array -> model -> extxyz attachment + rectangular CSV`

Attach global CV components to `Atoms.info` and per-atom arrays to `Atoms.arrays`. Resolve ambiguous one-dimensional outputs explicitly with `--attach structure` or `--attach atom`.

## Route D: WTMetaD reconstruction

`WTMetaD artifact or manifest + GASGaussian.txt + fes.yaml -> GASrGaussian.txt + GASFES.txt + FES.png`

Check that the artifact exposes the WT Gaussian parameters. Use `--bias-name` if several modules match.

## Route E: independent OPES

`structure + ordered CVs + OPES/flooding parameters -> OPESProcedure build source -> selected artifacts -> contract validation -> GAScfg.yaml + OPES line -> logs and restart files`

OPES does not use `cv_traj` or `bias_traj`. Its mutable compressed-kernel and normalization state is a separate ABI and must run through the `OPES` key, never `GASMD` or `MetaD`.

Keep `OPES_STATE.pt` with the matching full-step atomic file. Check the target for [format-2 restart support](../../pygas-opes/references/opes-contract.md#output-files). Use `OPES_COLVAR` for reweighting or flooding analysis.

## Stage boundaries and development validation

Independent graph compilation follows `$pygas-compile-workflow` and ends at the selected artifacts and exporter self-checks; it does not invoke the later deployment stages. The arrows describe possible workflows, not authorization to execute every stage. Model construction, offline annotation, FES reconstruction, prepared GPUMD handoff and an executed simulation have distinct completion conditions. Apply the scientific choices and checks needed by the requested stage; do not ask for an FES grid during a model-only build. Reuse recorded choices rather than asking again.

Keep local implementation regressions and full applicable deployment gates for development changes. Ordinary single-backend use does not require producing another backend; dual delivery and cross-backend claims do. A capability present on a development branch is usable only when the selected implementation actually provides it. Record missing required evidence without claiming deployment or scientific validation.
