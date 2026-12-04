# pyGAS User Guide

pyGAS defines collective variables (CVs) and bias potentials in PyTorch. You can use the same Python model in PyDyn or export a model file for GPU-Sampling. Before you begin, record the structure's atom order, atom groups, CV components and units, periodic boundaries, and neighbour cutoff. The example settings in this guide are for demonstration.

| To… | Start here |
| --- | --- |
| Compile a first model on a CPU | [Quick start](#quick-start) |
| Run biased MD from Python | [Use pyGAS in PyDyn](#pydyn) |
| Organize model building, validation, and analysis in the desktop workbench | [Use pyGAS in AIMatterLab](#aimatterlab) |
| Prepare a model for GPU-Sampling | [Choose a deployment format](#deployment), then [validate and prepare the run](#gpumd-setup) |
| Choose a bias or analyse existing output | [MetaD and WTMetaD](#metad), [OPES](#opes), or [trajectory CVs and path monitoring](#cv-and-monitor) |
| Edit or share a graph workflow | [Graph workflow editor](#graph-editor) |

See the [developer guide](DEVELOPER_GUIDE_CN.md) for interfaces, extension points, and version-specific validation. The [Chinese guide](pyGAS_User_Guide_CN.md) covers the same workflows.

<a id="quick-start"></a>
## Quick start

Use Python 3.10 or later in an environment that can import PyTorch. Run these commands from the root of this project's source checkout, or install a wheel built from this project. Compilation, the graph editor, and analysis work with the standalone pyGAS installation. The public PyPI distribution with the same name belongs to a separate project.

```bash
python -m pip install -e .
mkdir -p workspace/first-model
pygas compile aimlab-tools/tests/build/workflow.yaml \
  -m aimlab-tools/tests/build/model.xyz -c aimlab-tools/tests/build/GAScfg.yaml \
  --pt workspace/first-model/GASCVModel.pt --device cpu
```

For a wheel installation, use `python -c "import sysconfig; print(sysconfig.get_path('data'))"` to find the environment's data directory. Pass the three input paths from `share/pygas/aimlab-tools/tests/build/` under that directory to the compile command.

This two-atom example uses mean coordination as a single CV. In `workspace/first-model/`, the command writes `GASCVModel.pt`, `GASCVModel.manifest.json`, `GASCVModel.build.py`, and `GASCVModel.compile.json`. In the compile report, check that `ok` is `true` and the saved TorchScript reload check is `passed`. Choose a new output directory for another trial. To change the CV or bias, [import the example YAML into the graph editor](#graph-editor). [More CPU examples](../aimlab-tools/tests/README.md)

<a id="deployment"></a>
## Choose a deployment format

| Where you run | What you supply | Environment |
| --- | --- | --- |
| PyDyn | A Python model object or a model file supported by your PyDyn installation | Compatible PyDyn, pyGAS, PyTorch, and CuPy with CUDA. |
| GPU-Sampling with TorchScript | A `.pt` file, `GAScfg.yaml`, and a sampling line | A LibTorch/CUDA build that can load that TorchScript file. Test existing CUDA 11.8 setups in the target environment. |
| GPU-Sampling with AOTInductor (AOTI) | A `.pt2` file with its manifest, `GAScfg.yaml`, and a sampling line | Linux or WSL and an AOTI-enabled GPU-Sampling build. Exporter and loader must match the PyTorch/LibTorch base version, CUDA major/minor version, C++ ABI, GPU compute capability, and manifest constraints. The main validated stack uses PyTorch/LibTorch 2.13.0 and CUDA 12.9. |

A v2 workflow defaults to both model formats and a manifest and can also select one format. The `deployment_backend` setting selects the format used in the sampling line. Standalone `pygas compile` produces `.pt` when you omit the format flags. GPU-Sampling selects the backend from the file suffix. A `.pt2` load fails if the toolchain, dimensions, or capacities disagree with the manifest. Keep the artefact and original manifest together with their names and relative paths intact. See the [developer guide](DEVELOPER_GUIDE_CN.md) for tensor order, internal precision, and compiler settings.

<a id="pydyn"></a>
## Use pyGAS in PyDyn

PyDyn evaluates the physical force and advances the integrator. pyGAS provides the CV, bias force, and sampling state. PyDyn's `LinearCombinationForceModel` adds the physical and bias contributions. The bias object publishes the sampling state and bias-force packet for each completed MD step.

Install this project's pyGAS and a PyDyn build with force composition, simulation hooks, and component checkpoints in the same Python environment. The interface reference is the upstream GitLab `main@2cbc4b8`. Follow the PyDyn install instructions for your CUDA extra. For CUDA 12, run `python -m pip install -e '.[cuda12]'` in the PyDyn source checkout. PyTorch and CuPy must use the same CUDA device. [PyDyn upstream source and setup](https://gitlab.com/bigd4/pydyn/-/tree/2cbc4b81117088bd4981a36db5fe0927cf76d487)

Prepare the ASE `atoms`, sampling `config`, physical force model `physical_model`, simulation `context`, timestep `dt`, and list of `initializers`. The example uses NVE. You can also pass a hand-written `torch.nn.Module` directly to `PyGASForceModel`.

```python
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.neighbors import CudaNeighborList
from pydyn.state import State
from pygas import build_model
from pygas.pydyn import PyGASForceModel

model = build_model("workflow.yaml", atoms=atoms, device="cuda:0")
neighbor_list = CudaNeighborList(len(atoms), config.max_neighbors, config.neighbor_rc)
bias = PyGASForceModel(model, config, neighbor_list, device="cuda:0", backend="eager")
total = LinearCombinationForceModel({"physical": physical_model, "bias": bias})
evaluator = ForceEvaluator.from_model(total)
state = State().from_atoms(atoms)
sim = Simulation(state, context, dt, initializers, VelocityVerlet(evaluator), hooks=[bias])
```

Import `SamplingConfig` from `pygas.runtime` to create `config`. It records the `mode` (`cvonly`, `static`, `metad`, `wtmetad`, or `opes`), ordered atomic numbers, CV dimension, neighbour cutoff, and capacities. Use `tuple(int(z) for z in atoms.numbers)` to pass Python integers. Set the deposition interval for MetaD or WTMetaD. OPES reads `pace` from the model. The neighbour-list cutoff must equal `neighbor_rc`. Create one bias object per trajectory, then advance the configured simulation with `sim.run(nsteps)`.

- `backend="eager"` calls the Python model directly. By default a Python model is compiled to TorchScript in memory. File inputs select the backend by file suffix or manifest.
- The bridge supports the built-in non-spin NVE, Nose–Hoover and Berendsen NVT, and MTTK NPT. It supports the `RemoveCOMMomentum` constraint. Use a constant positive timestep and float64 three-dimensional periodic geometry on the same CUDA device. A right-handed cell must have heights greater than twice the neighbour cutoff.
- Static bias can use PyDyn's native resident path. The host needs version 1 of `pydyn.dynamics.resident_api` and optional native extensions built for the current CUDA and PyTorch environment. Use one `NEPForceModel` with the candidate-neighbour interface and `neighbor_backend="pydyn"`. Keep both default unit weights, and call `SharedNeighborList.bind({"physical": physical_model, "bias": bias})` before constructing the simulation. Import `SharedNeighborList` from `pydyn.neighbors`. Select `mode="static"` and a `pairs_v1` TorchScript model. Set `backend="torchscript"` in the example or pass a saved `.pt` file.
- Call `sim.prepare(backend="device")` and check `execution_type` and `native_fragments` in the report. When the report lists `Original pyGAS TorchScript forward/backward (dynamic pairs)`, the native loop evaluates the bias. Eager, AOTI, dynamic sampling, non-unit weights, and configurations that enable `retain_component_energy` or `debug_neighbor_checks` continue through the Python or hybrid path.
- Call `pygas.pydyn.save_checkpoint(sim, path, physical_id=...)` after a complete step to save one binary file. Create a continuation simulation with the same configuration and force weights, an empty `initializer`, a fresh bias, and a new log directory. Call `pygas.pydyn.load_checkpoint(sim, path, physical_id=...)` before initialization or execution. Use a `physical_id` that identifies the physical potential and its parameters, preferably with a potential-file hash. Use the same model artifact or the source and environment that reproduce its identity. Keep the same runtime environment and integration path when you need bitwise replay.

For a legacy `pydyn-pygas-pair-v1` JSON checkpoint, keep its manifest and companion files and use the original loader in the matching environment, for example `pydyn.bias.load_checkpoint(sim, bias, path, physical_id=...)`. The new loader recognises this format. To migrate just the atomic structure, start a fresh simulation with a new clock and empty bias history. For an exact migration, verify replay of the complete step and the first bias-force packet in the target environment before writing to a new path and retaining the original files.

`build_model` accepts a v2 workflow YAML file or graph dictionary. Pass ASE `Atoms` to bind the atom order or set `settings.atoms_path` in the graph. Relative dependencies declared in YAML resolve from its directory. Use trusted inputs, since parameters may contain Python expressions.

<a id="aimatterlab"></a>
## Use pyGAS in AIMatterLab

AIMatterLab is a desktop workbench for scientific computing that grew out of GPU Sampling Studio. Under **Tools and Resources → Third-party Tool Packages**, you can register a version of a tool and use the checks and execution options available for that tool and environment. pyGAS supplies four production entry points for model building, saved-model validation, WTMetaD reweighting, and OPES reweighting. For example, the workbench can run a rendered `build_bias.py`, pass the model and a representative structure to the validator, and hand the validated model to the MD engine configured in the target environment. You can also reweight existing sampling logs as a separate operation.

| File in `aimlab-tools/` | Purpose |
| --- | --- |
| [manifest.json](../aimlab-tools/manifest.json) | Machine-readable tool and environment declaration with commands, inputs, outputs, and minimal checks. |
| [SKILL.md](../aimlab-tools/SKILL.md) | Instructions for the workbench agent. |
| [manual.md](../aimlab-tools/manual.md) | Input preparation, parameters, and commands for users. |
| [runtime-composition.md](../aimlab-tools/runtime-composition.md) | How to hand models to GPU-Sampling or PyDyn, with the required environment and checks for each combination. |
| [tests/](../aimlab-tools/tests/README.md) | Small runnable examples, including CPU entry-point checks and a separate static-model handoff example. |

Register the pyGAS source directory and revision in AIMatterLab, and install the corresponding version in the target environment. Graph editing in the workbench requires an adapter for the current pyGAS source revision. After the catalog loads, render `build_bias.py` using the task's CV graph and structure. Run the script in the registered environment and check its outputs. If the workbench cannot read the new catalog, edit the graph in `pygas gui` and compile the complete graph YAML with `pygas compile`. [Runtime composition](../aimlab-tools/runtime-composition.md) · [AIMatterLab project](https://github.com/tensor4627/AIMatterLab)

## 1. CVs, switch functions, and NEP-descriptor ML CVs

### 1.1 From a structure to a CV

For periodic structures, many layers first construct directed neighbour edges using a minimum-image displacement:

$$
\mathbf r_{ij}=\left[(\mathbf R_j-\mathbf R_i)\mathbf H^{-1}-\operatorname{round}\left((\mathbf R_j-\mathbf R_i)\mathbf H^{-1}\right)\right]\mathbf H .
$$

Here `cell=H` stores lattice vectors by rows, `side_array[:,0]` is the centre atom, and `side_array[:,1]` is its neighbour. Positions, cells, and distances normally use Å; energies use eV; temperatures use K. GPUMD deployment uses CUDA `float64`, so validate shape, finiteness, atom count, and atom order on representative structures both before and after saving `.pt`.

The usual data flow is `Neighbor` → `CV` → `Switch/Reduce` → a fixed-size `cv_now` → biasing or logging. A per-atom result does not automatically become a global CV: explicitly define a mean, sum, minimum, or selected subset.

### 1.2 Smooth switch functions

A switch function maps a distance or scalar smoothly to a 0–1 contact/bond value. It avoids discontinuous forces and can weight neighbours. Let the input be `r`.

| Layer | Formula and role | Parameters |
| --- | --- | --- |
| `MoreThanCubic` | With $u=\mathrm{clip}[(r-d_0)/(d_{max}-d_0),0,1]$, returns $3u^2-2u^3$: 0 at small `r`, 1 at large `r`. | `d0`: onset; `dmax`: value 1. Both use the units of `r`. |
| `LessThanCubic` | With the same $u$, returns $1-3u^2+2u^3$: 1 at small `r`, 0 at large `r`. | `d0`, `dmax`; require `dmax>d0`. |
| `LessThanRational` | $x=\max[0,(r-d_0)/r_0]$, $s=(1-x^n)/(1-x^m)$, normalized with its cutoff value $s_c$ as $(s-s_c)/(1-s_c)$. Often used for continuous coordination. | `d0`: shift; `r0`: decay scale; `nn`, `mm`: sharpness; `cutoff`: normalization reference. Avoid values at which the denominator is zero. |
| `LessThanRationalProtect` | $s=(1+x^n)^{-1}$, normalized at the cutoff and clipped to [0,1]. Values beyond the cutoff are zero. | `d0`, `r0`, `nn`, and `cutoff`. |
| `Mean` | $\bar x=N^{-1}\sum_i x_i$. | No parameter; often turns a per-atom CV into one scalar. |
| `SoftMin` | $-\lambda^{-1}\log\sum_i e^{-\lambda x_i}$, a differentiable approximation to $\min_i x_i$. | Larger `lam` is closer to a minimum but sharper numerically; `dim` is the reduction dimension. |
| `Minimum1D` | $\beta/\log\sum_i\exp(\beta/x_i)$. | `beta` has the input unit; values near zero are unstable. Avoid it for new work unless tested specifically. |

Plot a proposed switch and inspect it at typical bond lengths, shell gaps, and at `neighbor_rc`. `neighbor_rc` must cover every distance for which the switch/CV can contribute; otherwise GPUMD will never provide those neighbours to the model.

### 1.3 Built-in CVs and their targets

| Family | Layer | Output and target |
| --- | --- | --- |
| Coordination and local order | `CoordNum` | Per centre atom $C_i=\sum_j s(r_{ij})$; reduce with `Mean` for an average coordination. |
| Structural order | `Q4`, `Q6` | Steinhardt order parameters from switch-weighted spherical harmonics $Y_{lm}(\hat r_{ij})$. `Q6` also offers `local_q6` and `global_q6`; generically $Q_l=\sqrt{4\pi/(2l+1)\sum_m|q_{lm}|^2}$. Useful for crystal/liquid and local-orientation discrimination. |
| Tetrahedrality | `Tetrahedral` | Uses neighbour pairs within the cutoff with $\cos\theta<0.9$ to compute $1-3\sum(\cos\theta+1/3)^2/8$. The calculation requires at least one edge after filtering by distance. |
| Cell | `Volume`, `CellParam6d` | `Volume` is $\det H/scale$; `CellParam6d` takes six independent entries of the symmetric cell tensor divided by `scale`. Useful for phase transitions, strain, and NPT response. |
| Local environment | `EnvSim` | Compares local environments with reference `.xyz` data using `sigma`, `lambda_`, and optional type weighting. Reference structures, types, and order are part of the model. |
| Geometry/selection | `GeoCenter`, `GroupVector`, `ZoneSelect`, `IdxSelection` | Centre of selected atoms, vectors between specified groups, atoms inside a Cartesian box, and selected atom pairs. The latter three commonly return a value plus indices or an edge set, so add an explicit downstream operation before treating them as a final CV. |
| Torsion and distance | `Torsion`, `PeriodicTorsion`, `PairwiseDistanceMean` | Torsions are radians; `PeriodicTorsion` uses minimum-image bond vectors and is preferable for periodic systems. `PairwiseDistanceMean.forward` returns the mean nearest-neighbour distance. Both follow the GPUMD/ASE row-lattice-vector convention and run on CPU or CUDA; periodic image selection is detached from autograd while the final Cartesian reconstruction retains cell gradients. |
| Entropy and distributions | `PairEntropy`, `Wasserstein1D` | `PairEntropy` integrates a Gaussian-smoothed radial distribution using `sigma`, `r_ic/r_oc`, and `dx`. `Wasserstein1D` uses KDE/histograms to turn a 1-D distribution change into a scalar distance. |
| Discriminator | `GaussianDiscriminator` | Gives the posterior probability for one of two Gaussian classes from a 2-D input. `mu1/mu2` and `cov1/cov2` come from labelled/training data and covariances must be positive definite. |

### 1.4 Machine-learning CVs based on NEP descriptors

`NEPDescriptor3b` and `NEPDescriptor3bOptimized` produce a fixed-length two-body/three-body descriptor for every atom; they do not, by themselves, produce a trained scalar CV. For cutoff $r_c$, their smooth cutoff is

$$
f_c(r)=\tfrac12[\cos(\pi r/r_c)+1]\quad(r\le r_c),\qquad x=2r/r_c-1 .
$$

For centre atom $i$ and neighbour type $t$, the two-body feature is

$$
G^{(2)}_{i,n,t}=\sum_{j\in t}f_c(r_{ij})T_n(x_{ij}),
$$

where $T_n$ is a Chebyshev polynomial. For neighbour pairs $j<k$, the three-body feature accumulates

$$
G^{(3)}_{i,n,l,(t,u)}=\sum_{j<k} f_c(r_{ij})f_c(r_{ik})T_n(x_{ij})T_n(x_{ik})P_l(\cos\theta_{jik}),
$$

where $P_l$ is a Legendre polynomial and `(t,u)` is an unordered neighbour-type pair. The output shape is `(N,F)` with

$$
F=n_{radial}n_{types}+n_{ang\_radial}n_{ang\_l}\,n_{pairs},\quad n_{pairs}=n_{types}(n_{types}+1)/2 .
$$

`cutoff` is the descriptor visibility radius; `n_radial` controls two-body radial resolution; `n_ang_radial` and `n_ang_l` control three-body radial/angular resolution; `atomic_types` fixes the element-to-type-slot mapping. The optimized implementation has the same target but uses moments to avoid explicit triplet enumeration.

To make an ML-CV, define and save the next operation explicitly: per-atom descriptor → atom-group mean/sum → PCA, linear weights, neural network, or `GaussianDiscriminator` → one or more CV components. Training data, labels, normalization mean/standard deviation, atom group, feature order, and reducer should be TorchScript buffers or traceable YAML metadata. NEP descriptors help build translation/global-rotation invariant local representations, but do not automatically guarantee robustness to atom reordering, partial PBC, or environments beyond the cutoff. Test wrapped translations, empty neighbours, atom ordering, and parity with the target GPU neighbour list.

<a id="metad"></a>
## 2. MetaD workflow and bias families

### 2.1 How MetaD works here

MetaD leaves the CV definition unchanged and accumulates a potential in visited CV space, pushing the system away from already sampled regions. For current CV $\mathbf s$ and historical centres $\mathbf s_k$, ordinary Gaussian bias is

$$
V(\mathbf s)=\sum_k w_k\exp\left[-\frac12\sum_{a\in A}\frac{\Delta s_{a,k}^2}{\sigma_a^2}\right].
$$

`sigma[a]` is the hill width of CV component `a`; `weight` is its height in eV. `scale[a]==0` removes that component from the Gaussian distance, but it remains in `cv_now` and history; it does not remove the component from the model. Periodic Gaussian classes wrap the difference. Use a range centred on zero to obtain the shortest periodic difference, for example `[-π, π]` for radians. The Python constructor takes `pdl`.

Subclass `MetaDProcedure` or `WTMetaDProcedure` and return the bias energy plus current CV from `_cal_bias`. The base class differentiates with respect to positions and cell, then writes force $\mathbf F=-\partial V/\partial\mathbf R$, virial, `bias`, and `cv_now`. CV graphs must therefore be differentiable and their output dimension must equal `GAScfg.yaml:cv_size`.

Recommended workflow:

1. Freeze structure, atom order, CV definition, units, bounds, periodicity, `neighbor_rc/max_neighbors`, and `cv_size`.
2. Use `pygas.export_model_bundle` to write `.pt`, `.pt2`, or both formats. Reload the actual deployment artifact.
3. Run `pygas-check-gpumd-contract` on representative structures and inspect bias, CV, force, virial keys/shapes/dtypes/finiteness and force direction; for `.pt2`, also verify manifest versions and dynamic ranges.
4. Generate matching `simulation/GAScfg.yaml` and `results/run.in.snippet`; only then perform a minimal run with the target CUDA/libtorch/GPUMD build.

The bias route uses `GASMD MODEL ../simulation/GAScfg.yaml`, where `MODEL` may be `.pt` or `.pt2` (`MetaD` is also accepted in the deployed route). At minimum, `GAScfg.yaml` must align `n_atoms`, `cv_size`, `neighbor_rc`, `max_neighbors`, all intervals, and `max_cv_nums` with the model and planned trajectory length.

### 2.2 Available biases

| Bias layer | Role | Key parameters and use |
| --- | --- | --- |
| `MetaDGaussianBias` | Ordinary MetaD with fixed-height Gaussian hills. | `sigma`, `weight`, `scale`. |
| `MetaDPDGaussianBias` | Ordinary MetaD for periodic CVs. | Supply a zero-centred difference range per component using `pdl`. |
| `WTMetaDGaussianBias` | Well-tempered MetaD: hills decrease with historical bias, $w_k=w\exp[-V_k/(k_BT(\gamma-1))]$. | `temp>0`, $\mathrm{bias\_factor}=\gamma>1$, `sigma`, `weight`. Use when late sampling should gradually converge instead of filling indefinitely. |
| `WTMetaDGaussianCachedWeightsBias` | Exact WTMetaD with cached deposition weights. | Append-only history only. It avoids recomputing tempering exponentials after every step, but does not reduce Gaussian summation. |
| `WTMetaDGaussianCachedHistoryBias` | Exact WTMetaD with cached internal-dtype history and weights. | Set `cast_history_internal_dtype=False`; the supplied history must be append-only. Rebuild the cache whenever the stored-history length changes. |
| `MetaDGaussianCutoffBias` / `WTMetaDGaussianCutoffBias` | Opt-in compact-support approximation. | `cutoff_factor` is the radial distance $\sqrt{\sum_a(\Delta s_a/\sigma_a)^2}$, not a squared exponent threshold. Hills outside it contribute exactly zero. |
| `MetaDGaussianNeighborListBias` / `WTMetaDGaussianNeighborListBias` | Cutoff plus a cached CV-space Verlet list. | `skin_factor>0`; rebuild on history growth or normalized CV displacement of one skin. The inner cutoff is still applied every step. |
| `MetaDGaussianGridBias` / `WTMetaDGaussianGridBias` | Two-dimensional, non-periodic precomputed bias/gradient grid. | Approximate and restart-specific: grid bounds must contain the sampled CV, and the embedded initial-history length must match the loaded prefix. New append-only hills update the grid. |
| `FFWTPDMetaDGaussianBias` | Well-tempered MetaD for periodic CVs. | Use WTMetaD parameters and a difference range per component. Set `pdl`. |
| `FlexibleWallBias` | Quadratic lower and upper walls outside a chosen region. | `lb/ub` initial bounds, `lk/uk` force constants, `lstep/ustep` bound motion per stored history entry, `lgrow/ugrow` force-constant growth. Fixed equal bounds/constants implement an umbrella. |

The implemented wall is $V_{wall}=\frac12k_l\min(s-l,0)^2+\frac12k_u\min(u-s,0)^2$. After `h` stored CVs, bounds become `lb+h*lstep` and `ub+h*ustep`, and the constants may grow. A wall confines a sampling region; it does not cure an inadequate CV or inappropriate hill parameters.

Do not assume that cutoff, CV-space neighbour lists, or grids are faster. On a GPU, a dense one- or two-CV sum can be a small fused workload, while `nonzero`, gathered indices, cache checks, and interpolation add kernel-launch overhead. Benchmark the complete saved model and the target GPU-Sampling executable at representative hill counts. Validate bias and CV gradients over a trajectory, then atomic forces and virial on representative structures. A cutoff or grid is an approximation even when its measured error is small; only the two cached WTMetaD variants above retain the full Gaussian sum.

#### Choose an acceleration method

The two WT cache classes retain the full Gaussian sum. For CachedHistory, set `cast_history_internal_dtype=False` and compare at the same internal precision. Append history rows without editing earlier rows. Before saving a warmed cache, call `reset_cache()` on the bias submodule, then save, reload, and validate. Grid is a two-dimensional nonperiodic approximation. Check its bounds, nonzero `scale`, starting history, bias, forces, and virial. Stateful caches, CV-space neighbour lists, and grids export as `.pt`. Use a hand-written build script that supports your chosen class.

### 2.3 Output, reweighting, and evidence of convergence

GPU-Sampling's `GASCVlog.txt` records the current bias, each CV, and the mean bias force. `GASGaussian.txt` records the bias and CV centre at each deposition. Set the two intervals with `cv_log_interval` and `cv_storage_interval`. To continue, keep the original model, matching atomic structure, and hill history. Pass the history as the optional fourth item on the `GASMD` or `MetaD` line. A restart from text hills can differ slightly from an uninterrupted run.

For a well-tempered Gaussian model, run:

```text
pygas reweight MODEL_OR_MANIFEST results/GASGaussian.txt analysis/fes.yaml \
  --rbias-out analysis/GASrGaussian.txt --fes-out analysis/GASFES.txt \
  --png-out analysis/FES.png
```

The example writes three outputs to the task's existing `analysis/` directory. With a `.pt2` input, the command reads WTMetaD parameters from the matching manifest and can run on a CPU. `fes.yaml` needs equal-length `grid_min`, `grid_max`, and `grid_bins`; it can also set `rct_stride`, `cv_labels`, and `max_free_energy`. Never pass `GASCVlog.txt` directly as a hill file. Recovering hills from a 1-D CV log first requires validation of storage/log intervals and bias phase.

A smooth FES is not proof of convergence. Report hill count, grid, periodic handling, sampled coverage, independent-trajectory overlap, 75%–100% surface changes, tail hill height, and effective sample size. Stability only inside disjoint sampled regions does not justify a global free-energy difference.

<a id="opes"></a>
## 3. PLUMED-style OPES

OPES represents sampled distributions with compressed kernels. GPU-Sampling from commit `644f53e7` can restore the bias force applied on a deposition step. Check the executable version before you start. See the PyDyn section for its single-file full-step checkpoints. [Use pyGAS in PyDyn](#pydyn)

### 3.1 Set up OPES

OPES passes kernel centres, widths, heights, and update statistics from one step to the next. In GPU-Sampling, add an OPES command to `run.in`. Model and configuration paths are relative to the run directory.

```text
OPES MODEL ../simulation/GAScfg.yaml [OPES_STATE.pt]
```

When the fourth argument is present, it overrides `opes_state_path`: GPU-Sampling loads that file and writes subsequent exact checkpoints back to the same path. Copy the source checkpoint before continuation if it must remain immutable.

A hand-written model subclasses `OPESProcedure` and implements `_cal_cv(pos, cell, side_array)`. Supply `Settings.cv_size` and an `OPES` mapping. Use eV for energy, K for temperature, and the native units of each CV for `sigma` and periodic boundaries.

### 3.2 `METAD`, `EXPLORE`, and kernel compression

`mode: METAD` estimates the reweighted unbiased distribution and applies

$$
V_n(\mathbf s)=k_BT(1-1/\gamma)\log[P_n(\mathbf s)/Z_n+\epsilon].
$$

`mode: EXPLORE` estimates the sampled well-tempered target distribution, uses unweighted kernels, and changes the bias prefactor to $\gamma-1$. The former aims to stabilize a reweighted FES quickly; the latter lets the bias change more strongly and is useful for exploring a new system or diagnosing a degenerate CV. Both follow PLUMED's first-update skip, deposit on `pace`, apply Silverman bandwidth shrinkage, and recursively merge nearby Gaussian kernels by moment matching. Compression usually keeps the active-kernel count far below the number of depositions; `compression_threshold: 0` disables it and can be expensive.

Record at least `mode`, `temperature`, `barrier`, `bias_factor`, `pace`, `sigma` or `ADAPTIVE`, `sigma_min`, per-component `periodic_min/periodic_max`, `compression_threshold`, `fixed_sigma`, `recursive_merge`, and `no_zed`. Set the two periodic bounds equal for a nonperiodic component. Missing `epsilon`, `kernel_cutoff`, and `adaptive_sigma_stride` use PLUMED's default relationships. Like PLUMED's `CALC_WORK`, `calc_work` is off by default.

The current implementation supports the single-walker mathematics of `OPES_METAD` and `OPES_METAD_EXPLORE`, full kernel summation, mixed periodic CVs, an `EXTRA_BIAS` model hook, excluded regions, kernel merging, and exact-state restart. PLUMED MPI multiple walkers, its experimental kernel neighbour list, and `OPES_EXPANDED` are not implemented and must not be reported as equivalent.

`_cal_extra_bias` must return the energy of an additional bias that is already applied to the dynamics by another mechanism. OPES includes it in deposition and reweighting weights but does not apply its force; defining a wall only in this hook is invalid.

### 3.3 Output, exact restart, and reweighting

OPES-specific `GAScfg.yaml` fields are `opes_max_kernels`, `opes_state_interval`, `opes_state_path`, `opes_kernels_path`, `opes_stop_on_status`, and `opes_stop_status`. Runtime files are:

- `OPES_COLVAR`: a `#! FIELDS` time series containing `bias`, ordered CVs, `extra_bias`, `rct`, `zed`, `neff`, `nker`, `work`, excluded/status values, and deposition/merge diagnostics.
- `OPES_KERNELS`: one audit record for every actual deposition, with centre, width, height, and log-weight. It is not an exact state.
- `OPES_STATE.pt.xyz` stores the atomic structure and velocities from the same completed step. For a custom `opes_state_path`, append `.xyz` to the entire state path.
- `OPES_STATE.pt` stores the kernels, statistics, model-parameter metadata, and next-step index. GPU-Sampling builds with exact deposition-step restart also save the bias energy, per-atom bias forces, and nine bias virial components actually applied at that step.

Set `opes_state_interval` for periodic saves. Current GPU-Sampling also saves the pair at the end of each `run` segment and on a status stop. An interval of 0 disables periodic saves. `dump_restart` controls ordinary atomic output on its own schedule.

#### Continue a run

1. Create a new run directory. Copy the matching `OPES_STATE.pt` and `OPES_STATE.pt.xyz` from the same completed step, and copy the paired structure to `model.xyz`. Preserve the original model, physical potential, atom order, and any separate ensemble restart state.
2. Append the copied state path to the OPES line in `run.in`, for example `OPES ../simulation/GASCVModel.pt ../simulation/GAScfg.yaml OPES_STATE.pt`. GPU-Sampling reads and later writes the same path.
3. Use a short continuation to compare step numbers, CVs, bias, kernel counts, and atomic trajectories. The deposition step computes its force from the previous kernels, then updates them. The new checkpoint restores the saved bias force before evaluation continues at `next_step`.

If a file replacement is interrupted and the pair no longer matches, try the retained `<state>.xyz.previous` and verify the geometry and step. Format 2 describes one classical configuration. It provides no separate sampling checkpoint for each PIMD bead.

If kernel capacity is exhausted, continue from the last complete pair. TorchScript can read a smaller checkpoint after you increase `opes_max_kernels`. A `.pt2` package has fixed kernel capacity. Re-export and validate a package at the new capacity first.

#### Reweight the trajectory

PLUMED's `rct`/`c(t)` and `zed` are convergence diagnostics, not reweighting offsets. Use umbrella weights from the instantaneous total bias, $w_t\propto\exp[\beta(V_t+V_t^{extra})]$:

```text
pygas opes-reweight results/OPES_COLVAR analysis/opes-fes.yaml \
  --fes-out analysis/OPES_FES.txt --npz-out analysis/OPES_FES.npz \
  --png-out analysis/OPES_FES.png --summary-out analysis/OPES_FES_summary.json
```

Use the names in the log's `#! FIELDS` header. GPU-Sampling currently writes `cv_0` and `cv_1`, and PyDyn writes `cv0` and `cv1`. PNG output works without a graphical display.

`opes-fes.yaml` supplies `cv_columns`, `temperature`, `bins`, `lower`, and `upper`. Set `periodic` per dimension, or omit it when all dimensions are nonperiodic. For a model with an extra bias, add `extra_bias_columns: [extra_bias]`. Report effective sample size, finite-grid coverage, blockwise FES changes, and independent repeats rather than only a smooth contour plot.

### 3.4 OPES flooding and path exploration

Flooding uses the same OPES state machine, while the model overrides `_cal_excluded_region(cv)` so the transition region is nonzero and receives no kernels. It can also override `_cal_status(cv)` and `_cal_committor(cv)`, for example `-1=source basin, 0=transition, 1=target basin`. Set `opes_stop_on_status: true` and `opes_stop_status: 1` to save restart files and stop in the target basin. The default `opes_stop_status: 0` stops on any nonzero status, including the source basin in this example. Use the same code for `target_status` in the analysis configuration.

Analyze independent flooding trajectories with:

```text
pygas opes-flooding results/run-*/OPES_COLVAR --config analysis/flooding.yaml \
  --summary-out analysis/OPES_flooding_summary.json \
  --png-out analysis/OPES_flooding_times.png
```

`flooding.yaml` must provide `temperature` and `time_step`, where `time_step` is the physical time per MD step rather than the interval between logged rows. The analysis integrates $\exp(\beta V)$ on the actual `step` axis up to the first target hit, so nonuniform output intervals are handled explicitly. Interpret the result kinetically only after verifying that the transition region is unbiased, source/target boundary tests pass, trajectories are independent, and enough target events were observed.

<a id="cv-and-monitor"></a>
## 4. Log CVs, monitor paths, and set up a GPU-Sampling run

### 4.1 Log CVs from an existing trajectory or unbiased MD

| Task | Input and output |
| --- | --- |
| Annotate an existing trajectory | Give `analyze_trajectory.py` a model and an ASE-readable trajectory. It can write extended XYZ, a CSV table, and a plot of CV values by frame. |
| Log only CVs in GPU-Sampling | Use `Monitor MODEL GAScfg.yaml` with a CVOnly model. The log contains CV values from the initial frame and every `cv_log_interval` steps thereafter. Its default name is `MonCVlog.txt`. |
| Use the generated CVOnly line | The workspace tool generates `GASMD MODEL GAScfg.yaml`. This calls `CVOnlyProcedure` with zero bias, forces, and virial. Its log still has the GASMD bias and mean bias-force columns. Edit the line to use the dedicated `Monitor` command. |

Run the example below from the task directory. It attaches a fixed-length output to each structure. Replace the example cutoff of 3 Å with your model's cutoff.

```bash
SKILLS_ROOT=$(python -c 'from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)')
python "$SKILLS_ROOT/pygas-analyze-trajectory/scripts/analyze_trajectory.py" \
  simulation/GASCVModel.pt results/trajectory.xyz --cutoff 3.0 --attach structure \
  --output analysis/annotated.extxyz --csv analysis/cv.csv --plot analysis/cv-time.png
```

Check atom order, component order, and the CV on a representative frame. Use `--attach atom` for per-atom output. A one-dimensional output can happen to have the same length as the number of atoms, so specify the attachment explicitly. For `.pt2`, keep the matching manifest and pass `--device cuda`. Offline OPES starts from an empty state and updates over the selected frames. Read the original `OPES_COLVAR` for bias and steps from the actual MD run.

### 4.2 Detect events with PathSampling or FFS

A hand-written monitor subclasses `TorchPathSampling` and implements `_cal_commitor(pos, cell, side_array)`. It outputs a scalar `status` and a one-dimensional `commitor` (the fixed interface spelling), with `cv_size` components from `GAScfg.yaml`. Use `PathSampling MODEL GAScfg.yaml` or `FFSampling MODEL GAScfg.yaml`.

In the GPU-Sampling revision checked for this guide, the first log column is the engine's event code, followed by the `commitor` components. `+1` means the target was reached, `-1` means return or failure, and `0` means continue. If a terminal frame falls on a logging step, its row can appear twice.

- With the `target_stage` rules, `target_stage <= 1` stops on any nonzero model status. For `target_stage > 1`, reaching or exceeding that stage stops with success, and returning a status of 0 stops with failure.
- With `ffs_enabled`, the engine checks the `ffs_cv_index` component against the target and failure interfaces. The comparisons include equality. `ffs_stop_on_fail` controls whether the failure interface stops the run.

Check representative structures in each basin, on each interface, and on either side before starting long trajectories. [Status and configuration fields](../agents/skills/pygas-build-monitor-model/references/monitor-contract.md)

<a id="gpumd-setup"></a>
### 4.3 Validate the model and prepare a run directory

Within `workspace/<task>/`, keep the source structure in `input/`, build source in `build/`, models and shared settings in `simulation/`, raw outputs in `results/`, and analysis in `analysis/`.

Use the following saved-model check from the task directory. This example uses a CVOnly TorchScript model. Replace the cutoff and CV count with your values. Use `--mode bias` for MetaD. For OPES, use `--mode opes` and set `--kernel-capacity`. For `.pt2`, use the matching environment and pass `--device cuda`.

```bash
SKILLS_ROOT=$(python -c 'from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)')
python "$SKILLS_ROOT/pygas-check-gpumd-contract/scripts/validate_model.py" \
  simulation/GASCVModel.pt input/model.xyz --mode cvonly --cutoff 3.0 --cv-size 1
```

Check that the report has `ok: true`. For a new task, `manage_workspace.py init` generates `simulation/GAScfg.yaml` and `results/run.in.snippet`. For an existing task, you can use `write_gascfg.py`. Both provide `--help`. If a `.pt2` package and its manifest already use custom names, keep those names and relative paths in `simulation/` and check the sampling line yourself. The workspace importer can rename files while preserving the original manifest contents.

In `results/`, prepare the actual `model.xyz`, physical potential, and `run.in`. Add the sampling line to the physical force and integrator settings. Relative model and configuration paths resolve from the run directory. Run a short check there with the target executable. Inspect the CV, bias, actual neighbour counts, and expected history or restart files. Neighbour and OPES kernel overflows raise errors. A full MetaD hill buffer may only print a message, so verify the number of depositions. [Deployment configuration and checks](../agents/skills/pygas-check-gpumd-contract/SKILL.md)

<a id="graph-editor"></a>
## 5. Graph workflow editor (graph-gui)

### 5.1 Start and global settings

Install the wheel with `python -m pip install PATH_TO_WHEEL`, or run `python -m pip install -e .` from a source checkout. Launch the editor from your task's working directory.

```text
pygas gui --open
```

The editor opens in your browser. Use **Language** to switch between Chinese and English.

Use **Global configuration** to set the repository directory, work root, workspace, task name, structure path, neighbour cutoff/capacity, and output paths. With the wheel's bundled resources, the work root defaults to `workspace/` under the launch directory. With a source checkout, it defaults to `workspace/` under the selected repository. The workspace defaults to the work root and may instead be its child. On Windows, choose folders with **Browse**. Configuration generation and post-build model validation use the bundled helper scripts, with outputs written under `workspace/<task>/`.

### 5.2 Build a model from a structure

1. In **Global configuration**, set the structure, task directory, neighbour cutoff, and capacity. Choose `metad`, `cvonly`, or `opes`. A `metad` graph needs one Bias node. CVOnly and OPES graphs omit that node. Enter OPES parameters in `settings.opes`.
2. Connect Inputs, Neighbor, CV, and Outputs. Click an output port, then a compatible input port. Per-atom or per-edge output normally needs a Reduce node to become a fixed-length CV. The editor counts components for `cv_size`. For example, `CellParam6d` contributes six.
3. Choose **Save YAML + Markdown** for an editable `workflow.yaml` and a readable `workflow.md`. Saving also renders the build script. After editing the YAML, reload and save it again.
4. Select the artefact format and deployment backend, then choose **Build and validate model bundle**. Version 2 offers `.pt`, `.pt2`, or both. After building, the editor checks the file selected for deployment. When handing off both formats, check each file separately. AOTI requires a [matching Linux/CUDA toolchain](#deployment).

By default, the editor writes the build source, model, manifest, `GAScfg.yaml`, and sampling snippet to `simulation/`. Change the `run.in.snippet` location in the task settings if needed. When adding the sampling line to `results/run.in`, check that the paths resolve from the run directory.

### 5.3 Download a complete graph and import local YAML

At the top of **Global configuration**, **Download full YAML** downloads `workflow.yaml`; **Import local YAML** restores a selected file. These actions exchange graph data only, preserving complete v2 settings, nodes and parameters, edge order, and metadata. They require no local structure and create no tasks, scripts, configurations, or models. Existing server-path **Load YAML**, **Save**, and **Build** remain the local handoff workflow with their structure/workspace requirements.

Global configuration also exposes `dtype_expr`, `device_expr`, `max_cv_nums`, `cast_history_internal_dtype`, and `settings.scientific_metadata` JSON. OPES exposes `opes_kernel_capacity` and complete `settings.opes` JSON. Absent fields retain previous defaults. Downloading YAML does not package its referenced structures or files.

<a id="compile-workflow"></a>
### 5.4 Compile YAML on the current node

Place the graph YAML, structure, existing `GAScfg.yaml`, and reference files on a host with the target PyTorch environment. Each command below shows a separate way to build.

```text
pygas compile CV.yaml
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --device cpu
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --pt2 fast.pt2 --device cuda:0
```

The first command reads `model.xyz` and `GAScfg.yaml` from the working directory and writes `GASCVModel.pt` and its companion files there. Use `-m/-c` for other inputs and `--pt/--pt2` to select formats and paths. Command-line paths resolve from the working directory. Graph dependencies resolve from the YAML directory. A `.pt`-only build uses the graph's device by default. A `--pt2` request defaults to CUDA. Override either with `--device`. Use a new path for a separate version, or use `--overwrite` if you intend to replace existing output.

| Output | Meaning |
| --- | --- |
| Selected `.pt/.pt2` | Unselected formats are not generated. |
| Each output's matching-stem `.manifest.json` | ABI, environment, scientific metadata, and hashes; keep `.pt2` paired with it. |
| `<primary-stem>.build.py` | Complete rendered class and export entry point, independently rerunnable with unchanged input hashes. |
| `<primary-stem>.compile.json` | Actual inputs, overrides, dependencies, and outputs. |

The primary output is `.pt2` when selected and `.pt` otherwise. The source and compile records sit beside it. The report's `pygas_*` source entries record frozen hashes for `pygas/base/*.py`, the compiler, the renderer, and the component catalog. Recompile from YAML after changing inputs, dependencies, or project implementation.

Structure N and graph CV dimension must match GAScfg `n_atoms/cv_size`. Explicit cutoff, `max_neighbors`, `max_cv_nums`, or OPES capacity conflicts are hard errors. When `max_cv_nums` is omitted, the compiler takes it from GAScfg. External ABI remains float64 while declared internal float32 is preserved. `EnvSim.atoms_path` binds to the selected structure; carry `ref_path` and other references. A dynamic `EnvSim.ref_path` that cannot be resolved as a literal requires `settings.dependencies` or compilation is refused. Other hidden file reads in arbitrary expressions cannot be discovered generally; users must declare them completely. Preserve atom order and chemical atomic numbers rather than substituting potential type indices.

For example, record dependencies in YAML:

```yaml
settings:
  dependencies:
    - EnvSimReferences.xyz
    - reference_weights.npy
```

`--pt2` requires the project's current Linux/CUDA/PyTorch 2.13.0 stack and matching CUDA, C++ ABI, and GPU compute capability; production loading additionally requires matching LibTorch. Environment errors and AOTI requests for stateful MetaD caches/neighbor lists/grids fail without `.pt` fallback. Select `--pt` when the compatibility artifact is sufficient.

After compilation, follow the [deployment checks](#gpumd-setup) to validate the saved model, prepare the sampling line, and run a short check on the target engine. `pygas compile` reads its inputs and performs the build and saved-model self-checks.

### 5.5 Troubleshooting order

1. Graph validation fails: confirm one Inputs/Neighbor/Outputs, complete compatible port connections, no Bias in CVOnly/OPES, a Bias in MetaD, and explicit dimension-matched OPES sigma and periodic bounds.
2. Build fails: inspect layer parameters, atom groups, and reducer; make the final `cv_size` agree with every `sigma/scale/pdl` length.
3. Contract validation fails: inspect the selected model and applicable manifest, structure atom count/order, invertible cell, cutoff coverage, and output shape.
4. Only GPUMD fails: inspect CUDA/libtorch compatibility, the real neighbour list, `max_neighbors`, `GAScfg.yaml` intervals, and the `run.in` route. CPU success does not prove deployed success.

## Before starting a run

- Keep the workflow and build source. Validate each selected model file, and pair `.pt2` with its manifest.
- Check CV component order, units, atom order, cutoff, and neighbour and history capacities. Run a short check with the target engine and inspect its logs.
- To continue, keep atomic and sampling state from the same completed step. Current OPES uses `OPES_STATE.pt` with its companion `.xyz`. MetaD uses the original model and matching hill history.
- For analysis, record the output columns, time or steps, sampling coverage, and errors. Free-energy convergence requires separate trajectory evidence.
