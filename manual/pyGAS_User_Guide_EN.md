# pyGAS Beginner Guide

Developers should also read the [repository developer guide (Chinese)](DEVELOPER_GUIDE_CN.md), which consolidates repository architecture, tensor/state interfaces, extension points, GPU-Sampling integration, test evidence, and known limitations. This beginner guide focuses on user workflows and scientific definitions.

pyGAS defines collective variables (CVs) and bias potentials in PyTorch. Pass the same model to PyDyn as a Python object or export it as a `.pt` or `.pt2` artifact for GPU-Sampling. Keep each task in the git-ignored `workspace/<task>/`. Put source structure copies in `input/`, models and shared `GAScfg.yaml` in `simulation/`, and raw GPUMD outputs in `results/`. Keep `results/run.in.snippet` and the runnable `results/run.in` in the execution directory. Store trajectory annotations, CV-time plots, and free-energy analysis in `analysis/`.

> Scientific choices are not software defaults. Record or explicitly choose atom groups, atom/type ordering, units, periodic conventions, neighbour cutoff, CV boundaries, and FES grids. The formulas below explain the calculation; they do not choose parameters for a system.

### Deployment artifacts and CUDA compatibility

The existing `GASCVModel.pt` generation, `forward(Dict[str, Tensor])` ABI, old workflow/build scripts, and `run.in` remain unchanged. Workflow v2 can use `export_model_bundle` to add `GASCVModel.pt2` and `GASCVModel.manifest.json` under the same stem. GPU-Sampling selects the loader from the `.pt`/`.pt2` suffix without changing positional command arguments. An explicit `dual` build installs all three files atomically; the old standalone `.pt` workflow is independent of AOTI build success.

A `.pt2` is a Linux CUDA deployment binary, not a portable interchange format. Producer and loader must exactly match PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, and GPU compute capability, and satisfy manifest dtype, atom/CV, neighbour/history, and OPES-capacity ranges. Mismatch is a hard error with no silent fallback. PyTorch 2.13.0 has an official cu129 build, making CUDA 12.9 the primary AOTI lane; it has no cu118 build, so CUDA 11.8 retains the existing `.pt` compatibility lane. Other CUDA variants may use separately generated matching `.pt2` packages; a cu129 package must not be reused by cu118/cu132 loaders.

Bias/CVOnly `.pt2` inputs are ordered as `positions, cell, side_array, cv_traj, bias_traj, saved_cv_nums`, with `cv_now, bias, forces, virial` outputs. Monitor maps three structure tensors to `status, commitor`. OPES additionally passes and returns eight exact-state tensors. The export path uses explicit functional gradients and materializes zeros for disconnected inputs, so it does not need `0 * positions/cell` graph links; compatibility links remain in the old TorchScript implementation.

For OPES under PyTorch 2.13/cu129, the AOTI builder forcibly disables Inductor buffer reuse and inplace buffers so zero-valued scalar diagnostics, including initial-step outputs, cannot share output storage incorrectly. Callers cannot override this correctness setting, and the manifest records it in `aoti_compile_options`; other routes retain their requested/default compiler settings. The package still performs the strict numerical self-check, without relaxed tolerances or TorchScript fallback.

### MetaD acceleration strategies and environments

The 2026-10-10 release candidate passed short MD, history restart, and 132 pyGAS tests in a cu129 environment. Validate CUDA 11.8 and other target environments separately. For the build revision and scope of the checks, see [developer guide section 14.5](DEVELOPER_GUIDE_CN.md#evidence).

Activate the target PyTorch environment and run `python -m pip install -e '.[test]'` from the source checkout. Existing build scripts continue to use their specified bias classes and precision. Standard models can optionally use AOTI export.

| Usage | Additional requirements compared with the original `.pt` environment |
| --- | --- |
| Export either exact WTMetaD cache class to `.pt` and use `GASMD` | No new third-party dependencies or C++ ABI. Keep a PyTorch/LibTorch/CUDA environment that can load the TorchScript, including the existing CUDA 11.8 route. Validate the saved artifact and actual MD on older environments. |
| Export a standard model without mutable caches to `.pt2` | Linux/WSL, the currently supported PyTorch/LibTorch 2.13.0, matching CUDA major/minor, C++ ABI, and GPU compute capability. The main validated project stack is cu129 + CUDA 12.9. Rebuild GPUMD with `ENABLE_GAS_AOTI=ON` and retain the matching manifest. |

Cache, CV neighbour-list and grid classes contain internal state and currently support TorchScript only. `export_model_bundle` rejects `aoti` or dual-format requests for them immediately, with no fallback. A bundle with `formats=('torchscript',), deployment_backend='torchscript'` remains available, as do independent `torch.jit.script`/`torch.jit.save` builds.

Prefer `WTMetaDGaussianCachedWeightsBias` for the exact route, or use `WTMetaDGaussianCachedHistoryBias` with `Settings.cast_history_internal_dtype: false`. Both retain the complete Gaussian sum. CachedHistory is equivalent only to a baseline using the same internal dtype; internal float32 is a separate precision choice. History must be append-only: do not change its content at an unchanged length. Each deposition still rebuilds the complete cache. Before saving a warmed model, call `reset_cache()` on the relevant bias submodule, save, reload, and validate. Do not overwrite the deployment file with the warmed validation instance. GPUMD restart uses the original `.pt`, matching structure, and `GASGaussian.txt`.

Cutoff and CV NeighborList are explicit approximations; NeighborList is equivalent only to the same cutoff kernel. Grid is an experimental two-dimensional, nonperiodic approximation: both scale entries must be finite and nonzero, and the initial grid must match the history prefix. An out-of-range current CV or appended hill fails immediately. Its separately interpolated gradient is not the exact derivative of the bilinearly interpolated energy, so force/virial need separate validation. The new classes do not implement a periodic WTMetaD kernel and cannot directly replace `FFWTPDMetaDGaussianBias`. Use a handwritten build script; do not assume corresponding graph-editor nodes exist.

Inspect the full acceleration tool options with `python tools/benchmark_metad_model.py --help` (model calls on specified structures/history prefixes), `python tools/prepare_metad_benchmark.py --help` (GPUMD prefix cases), and `python tools/run_metad_benchmarks.py --help` (end-to-end comparison). Store outputs in the task's `workspace/<task>/analysis/` or `results/`. Timing and error comparisons must use the same structure, history, model precision, and potential.

### Runnable examples

The [AimLab examples](../aimlab-tools/tests/README.md) provide minimal inputs and scripts for graph compilation, model validation, WTMetaD reweighting, and OPES reweighting on a CPU. Run each example in a separate directory for its outputs.

### Use a model in Python and PyDyn

Install pyGAS with `python -m pip install PATH_TO_PYGAS_WHEEL` or run `python -m pip install -e .` from a source checkout. Import model components from `pygas.base` and `export_model_bundle` and `ArtifactRunner` from `pygas.export`. The historical `base.*`, `tools.*`, and `entrypoints.*` imports forward to the same implementations. Standalone model building and export require only the pyGAS environment.

To use PyDyn, install the pyGAS 0.2 series wheel from this project, then run `python -m pip install -e '.[sampling,cuda12]'` from a PyDyn checkout with the external sampling plugin interface. Select the corresponding `cuda11` extra for a CUDA 11 environment. Match PyTorch, CuPy, CUDA, and PyDyn's native components to the target environment. `pydyn.sampling` continues to expose the compatibility API, and `pydyn-sampling` and `python -m pydyn.sampling` continue to launch the workflow and analysis commands. Use the versioned consumer for a delivery that uses the historical `pydyn.bias` interface. See the [runtime composition guide](../aimlab-tools/runtime-composition.md).

`build_model` accepts a trusted workflow YAML, a graph dictionary, or a hand-written `torch.nn.Module`. Pass ASE `Atoms` to bind the actual structure and atom ordering, or use the graph's `settings.atoms_path`. Relative path literals in declared dependencies resolve from the YAML directory. The in-memory class source remains inspectable. If a class name collides with a component name or build variable, both in-memory and generated builds use the same `Workflow_` prefix. Graph parameters can contain Python expressions, so use inputs you wrote or reviewed.

```python
import pygas
from pygas.integrations.pydyn import BiasedForceEvaluator, PyGASForceModel

model = pygas.build_model("workflow.yaml", atoms=atoms, device="cuda:0")
bias = PyGASForceModel(model, config, neighbor_list, device="cuda:0", backend="eager")
evaluator = BiasedForceEvaluator(base_evaluator, bias)
# Use evaluator in the PyDyn ensemble and add the same bias to Simulation.hooks.
```

`config` is a `pygas.runtime.SamplingConfig`. Specify the model's `mode` (`cvonly`, `static`, `metad`, `wtmetad`, or `opes`), ordered atomic numbers, CV dimension, neighbour cutoff, and capacities. Supply a deposition interval for MetaD or WTMetaD. OPES takes its pace from the model. In the example, `neighbor_list` uses the same cutoff and `base_evaluator` supplies the physical force. Use a separate bias instance and history for each trajectory.

Set `backend="eager"` to call the in-memory Python model directly on CUDA. This path also accepts hand-written models that cannot be scripted. With no backend argument, an `nn.Module` uses the compatible in-memory TorchScript path and an artifact path selects its backend through its suffix or manifest. Static native resident execution requires an original `pairs_v1` TorchScript model and an eligible PyDyn configuration. The PyDyn plugin requires real CuPy/PyTorch CUDA and supports the built-in non-spin NVE, both built-in NVT ensembles, and MTTK NPT. To deploy an exportable model in GPU-Sampling, run `pygas compile` or `pygas.export.export_model_bundle` separately and validate the selected artifacts against the target toolchain.

Resume with paired PyDyn and sampling checkpoints and verify the model, backend, and state step. Retain the original model file for checkpoints created with a `.pt` artifact. The Python class path can affect the model hash in historical in-memory TorchScript checkpoints. Preserve the original environment or verify compatibility separately before resuming.

For an existing YAML file with `meta/settings/modules/pipeline`, use the following tool to generate a TorchScript build script. It supports `WTMetaD`, `MetaD`, and `AddForce`. Historical `MetaDObs` and `MetaCell` require their original procedure classes. Relative structure and model paths use the calling directory. Omit `-o` to print the source. Use `--run` with an output script path to execute the script and save a `.pt` file. Use trusted inputs with this tool when maintaining an older project. For new workflows, use the graph YAML described below.

```text
python -m pygas.tools.yaml_to_build legacy.yaml -o build.py --run
```

For an existing YAML file with `meta/settings/modules/pipeline`, use the following tool to generate a TorchScript build script. It supports `WTMetaD`, `MetaD`, and `AddForce`. Historical `MetaDObs` and `MetaCell` require their original procedure classes. Relative structure and model paths use the calling directory. Omit `-o` to print the source. Use `--run` with an output script path to execute the script and save a `.pt` file. Use trusted inputs with this tool when maintaining an older project. For new workflows, use the graph YAML described below.

```text
python -m pygas.tools.yaml_to_build legacy.yaml -o build.py --run
```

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
| `LessThanRationalProtect` | $s=(1+x^n)^{-1}$, also cutoff-normalized; values above `cutoff` are forced to 0 and the result is clipped to [0,1]. | Same parameters; prefer it when a protected hard cutoff is required. |
| `Mean` | $\bar x=N^{-1}\sum_i x_i$. | No parameter; often turns a per-atom CV into one scalar. |
| `SoftMin` | $-\lambda^{-1}\log\sum_i e^{-\lambda x_i}$, a differentiable approximation to $\min_i x_i$. | Larger `lam` is closer to a minimum but sharper numerically; `dim` is the reduction dimension. |
| `Mininum1D` (legacy spelling) | $\beta/\log\sum_i\exp(\beta/x_i)$. | `beta` has the input unit; values near zero are unstable. Avoid it for new work unless tested specifically. |

Plot a proposed switch and inspect it at typical bond lengths, shell gaps, and at `neighbor_rc`. `neighbor_rc` must cover every distance for which the switch/CV can contribute; otherwise GPUMD will never provide those neighbours to the model.

### 1.3 Built-in CVs and their targets

| Family | Layer | Output and target |
| --- | --- | --- |
| Coordination and local order | `CoordNum` | Per centre atom $C_i=\sum_j s(r_{ij})$; reduce with `Mean` for an average coordination. |
| Structural order | `Q4`, `Q6` | Steinhardt order parameters from switch-weighted spherical harmonics $Y_{lm}(\hat r_{ij})$. `Q6` also offers `local_q6` and `global_q6`; generically $Q_l=\sqrt{4\pi/(2l+1)\sum_m|q_{lm}|^2}$. Useful for crystal/liquid and local-orientation discrimination. |
| Tetrahedrality | `Tetrahedral` | For neighbour pairs within `cutoff`, accumulates $(\cos\theta+1/3)^2$; the implementation returns $1-3\sum(\cos\theta+1/3)^2/8$. Ensure the neighbour population and normalization match the scientific definition. |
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

## 2. MetaD workflow and bias families

### 2.1 How MetaD works here

MetaD leaves the CV definition unchanged and accumulates a potential in visited CV space, pushing the system away from already sampled regions. For current CV $\mathbf s$ and historical centres $\mathbf s_k$, ordinary Gaussian bias is

$$
V(\mathbf s)=\sum_k w_k\exp\left[-\frac12\sum_{a\in A}\frac{\Delta s_{a,k}^2}{\sigma_a^2}\right].
$$

`sigma[a]` is the hill width of CV component `a`; `weight` is its height in eV. `scale[a]==0` removes that component from the Gaussian distance, but it remains in `cv_now` and history; it does not remove the component from the model. Periodic-CV variants use each `[min,max]` row of `cv_wrap` to form wrapped differences.

Subclass `MetaDProcedure` or `WTMetaDProcedure` and return the bias energy plus current CV from `_cal_bias`. The base class differentiates with respect to positions and cell, then writes force $\mathbf F=-\partial V/\partial\mathbf R$, virial, `bias`, and `cv_now`. CV graphs must therefore be differentiable and their output dimension must equal `GAScfg.yaml:cv_size`.

Recommended workflow:

1. Freeze structure, atom order, CV definition, units, bounds, periodicity, `neighbor_rc/max_neighbors`, and `cv_size`.
2. For v1, save `torch.jit.script(model)` to `.pt` exactly as before. For v2, `export_model_bundle` may atomically create `.pt`, `.pt2`, and the manifest. Reload the actual deployment artifact in both cases.
3. Run `pygas-check-gpumd-contract` on representative structures and inspect bias, CV, force, virial keys/shapes/dtypes/finiteness and force direction; for `.pt2`, also verify manifest versions and dynamic ranges.
4. Generate matching `simulation/GAScfg.yaml` and `results/run.in.snippet`; only then perform a minimal run with the target CUDA/libtorch/GPUMD build.

The bias route uses `GASMD MODEL simulation/GAScfg.yaml`, where `MODEL` may be `.pt` or `.pt2` (`MetaD` is also accepted in the deployed route). At minimum, `GAScfg.yaml` must align `n_atoms`, `cv_size`, `neighbor_rc`, `max_neighbors`, all intervals, and `max_cv_nums` with the model and planned trajectory length.

### 2.2 Available biases

| Bias layer | Role | Key parameters and use |
| --- | --- | --- |
| `MetaDGaussianBias` | Ordinary MetaD with fixed-height Gaussian hills. | `sigma`, `weight`, `scale`. `clamp_factor` is retained for old build scripts but does not truncate this exact legacy class. |
| `MetaDPDGaussianBias` | Ordinary MetaD for periodic CVs. | Add `cv_wrap=[[min,max],...]`, one row for every CV component. |
| `WTMetaDGaussianBias` | Well-tempered MetaD: hills decrease with historical bias, $w_k=w\exp[-V_k/(k_BT(\gamma-1))]$. | `temp>0`, $\mathrm{bias\_factor}=\gamma>1$, `sigma`, `weight`. Use when late sampling should gradually converge instead of filling indefinitely. |
| `WTMetaDGaussianCachedWeightsBias` | Exact WTMetaD with cached deposition weights. | Append-only history only. It avoids recomputing tempering exponentials after every step, but does not reduce Gaussian summation. |
| `WTMetaDGaussianCachedHistoryBias` | Exact WTMetaD with cached internal-dtype history and weights. | Set `Settings.cast_history_internal_dtype: false`; the supplied history must be append-only. Rebuild the cache whenever the stored-history length changes. |
| `MetaDGaussianCutoffBias` / `WTMetaDGaussianCutoffBias` | Opt-in compact-support approximation. | `cutoff_factor` is the radial distance $\sqrt{\sum_a(\Delta s_a/\sigma_a)^2}$, not a squared exponent threshold. Hills outside it contribute exactly zero. |
| `MetaDGaussianNeighborListBias` / `WTMetaDGaussianNeighborListBias` | Cutoff plus a cached CV-space Verlet list. | `skin_factor>0`; rebuild on history growth or normalized CV displacement of one skin. The inner cutoff is still applied every step. |
| `MetaDGaussianGridBias` / `WTMetaDGaussianGridBias` | Two-dimensional, non-periodic precomputed bias/gradient grid. | Approximate and restart-specific: grid bounds must contain the sampled CV, and the embedded initial-history length must match the loaded prefix. New append-only hills update the grid. |
| `FFWTPDMetaDGaussianBias` | Periodic well-tempered MetaD. | WTMetaD parameters plus `cv_wrap`. |
| `OPESGaussianBias` | Legacy append-only OPES-like compatibility layer; it is not equivalent to PLUMED OPES. | Reproduce old models only. New work uses `OPESProcedure` and the independent `OPES` key in Section 3. Exported alias: `LegacyOPESGaussianBias`. |
| `OPESPDGaussianBias` | Periodic form of the same legacy compatibility layer. | Old models only. Exported alias: `LegacyOPESPDGaussianBias`. |
| `FlexibleWallBias` | Quadratic lower and upper walls outside a chosen region. | `lb/ub` initial bounds, `lk/uk` force constants, `lstep/ustep` bound motion per stored history entry, `lgrow/ugrow` force-constant growth. Fixed equal bounds/constants implement an umbrella. |

The implemented wall is $V_{wall}=\frac12k_l\min(s-l,0)^2+\frac12k_u\min(u-s,0)^2$. After `h` stored CVs, bounds become `lb+h*lstep` and `ub+h*ustep`, and the constants may grow. A wall confines a sampling region; it does not cure an inadequate CV or inappropriate hill parameters.

Do not assume that cutoff, CV-space neighbour lists, or grids are faster. On a GPU, a dense one- or two-CV sum can be a small fused workload, while `nonzero`, gathered indices, cache checks, and interpolation add kernel-launch overhead. Benchmark the complete saved model and the target GPU-Sampling executable at representative hill counts. Validate bias and CV gradients over a trajectory, then atomic forces and virial on representative structures. A cutoff or grid is an approximation even when its measured error is small; only the two cached WTMetaD variants above retain the full Gaussian sum.

### 2.3 Output, reweighting, and evidence of convergence

Bias-route `GASCVlog.txt` rows are `bias, CV_0, ..., CV_(D-1), mean_bias_force`. `GASGaussian.txt` stores deposition records, `bias, CV_0, ...`; it is not an ordinary CV trajectory. Supply it as the third GPUMD route argument when restarting.

For a well-tempered Gaussian model, run:

```text
pygas reweight MODEL_OR_MANIFEST results/GASGaussian.txt analysis/fes.yaml
```

This writes `GASrGaussian.txt`, `GASFES.txt`, and `FES.png` unless paths are overridden. `fes.yaml` needs equal-length `grid_min`, `grid_max`, and `grid_bins`/`grid_num`; it can also set `rct_stride`, `cv_labels`, and `max_free_energy`. Never pass `GASCVlog.txt` directly as a hill file. Recovering hills from a 1-D CV log first requires validation of storage/log intervals and bias phase.

A smooth FES is not proof of convergence. Report hill count, grid, periodic handling, sampled coverage, independent-trajectory overlap, 75%–100% surface changes, tail hill height, and effective sample size. Stability only inside disjoint sampled regions does not justify a global free-energy difference.

## 3. PLUMED-style OPES

For exact OPES continuation in GPU-Sampling, compare a continuous run with a split run for the intended workload. In the two-carbon NVE fixture, restarting on a deposition step recomputed the force in the C++ engine and changed subsequent CVs by about 2.88×10⁻⁸ with both the old and new models. A checkpoint taken between depositions passed the 10⁻¹⁰ comparison in this fixture. PyDyn uses its own paired checkpoint as described in the Python-model section.

### 3.1 Why OPES has an independent key

A mature OPES implementation cannot be obtained by replacing only the MetaD hill-height formula. It must preserve compressed kernel centres, widths, and heights together with `counter`, `sum_weights`, `sum_weights2`, `Zed`, KDE normalization, adaptive-width statistics, and the first-update flag. `OPESProcedure` therefore has an independent state-dictionary ABI. GPU-Sampling runs it with:

```text
OPES MODEL simulation/GAScfg.yaml [results/OPES_STATE.pt]
```

When the fourth argument is present, it overrides `opes_state_path`: GPU-Sampling loads that file and writes subsequent exact checkpoints back to the same path. Copy the source checkpoint before continuation if it must remain immutable.

The old `GASMD`/`MetaD` route and its `cv_traj`/`bias_traj` semantics remain unchanged. An OPES state is not interchangeable with `GASGaussian.txt`. Subclass `OPESProcedure` and implement `_cal_cv(pos, cell, side_array)`. The constructor mapping must contain `Settings.cv_size` and `OPES`; energies are eV, temperature is K, and sigma/periodic bounds use each CV's native units.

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
- `OPES_STATE.pt` stores the kernels, statistics, model-parameter metadata, and next-step index. GPU-Sampling builds with exact deposition-step restart also save the bias energy, per-atom bias forces, and nine bias virial components actually applied at that step.

GPU-Sampling builds with this fix write a pair of files at a completed step. The default names are `OPES_STATE.pt` and `OPES_STATE.pt.xyz`. A custom `opes_state_path` uses the same path with `.xyz` appended for the atomic file. To continue, copy the paired atomic file to `model.xyz` in the new run directory and pass the paired state file as the last argument of the `OPES` command. Ordinary `dump_restart` retains its own output interval. Earlier GPU-Sampling builds pair the state with a same-step `restart.xyz`; use matching `opes_state_interval` and `dump_restart` intervals for periodic saves with those builds. If kernel capacity is exhausted, increase the capacity and restart from the last complete pair.

With a GPU-Sampling build that supports this feature, the integrator uses the saved bias contribution once, then resumes evaluation and updates at `next_step`. On a deposition step, the applied force comes from the kernels before the update, while the checkpoint contains the updated kernels. Older archives lack the applied force and the legacy restart path recalculates it from the saved kernels. For step-by-step reproduction, use a paired checkpoint that contains the applied force. If only older archives are available, replay from an earlier known starting point and compare trajectories. This capability depends on the GPU-Sampling builds that write and read the checkpoint. Upgrading the Python package or re-exporting a model cannot recover a missing force.
Atomic restart cell values, positions, masses, and velocities are written with 17 significant digits. Compare kernel counts, step indices, per-step biases, atomic positions and velocities, and state tensors, allowing for binary64 unit conversion.

PLUMED's `rct`/`c(t)` and `zed` are convergence diagnostics, not reweighting offsets. Use umbrella weights from the instantaneous total bias, $w_t\propto\exp[\beta(V_t+V_t^{extra})]$:

```text
pygas opes-reweight results/OPES_COLVAR analysis/opes-fes.yaml \
  --fes-out analysis/OPES_FES.txt --npz-out analysis/OPES_FES.npz \
  --png-out analysis/OPES_FES.png --summary-out analysis/OPES_FES_summary.json
```

The command creates parent directories for every output and renders PNG files
with the headless Agg backend, so it works directly in terminals, WSL, and CI.

`opes-fes.yaml` supplies `cv_columns`, `temperature`, `bins`, `lower`, `upper`, and `periodic`; for a model with an extra bias, add `extra_bias_columns: [extra_bias]`. Report effective sample size, finite-grid coverage, blockwise FES changes, and independent repeats rather than only a smooth contour plot.

### 3.4 OPES flooding and path exploration

Flooding uses the same OPES state machine, while the model overrides `_cal_excluded_region(cv)` so the transition region is nonzero and receives no kernels. It can also override `_cal_status(cv)` and `_cal_committor(cv)`, for example `-1=source basin, 0=transition, 1=target basin`. With `opes_stop_on_status: true`, GPU-Sampling saves both OPES and atomic restart states before stopping at the requested terminal status.

Analyze independent flooding trajectories with:

```text
pygas opes-flooding results/run-*/OPES_COLVAR --config analysis/flooding.yaml \
  --summary-out analysis/OPES_flooding_summary.json \
  --png-out analysis/OPES_flooding_times.png
```

`flooding.yaml` must provide `temperature` and `time_step`, where `time_step` is the physical time per MD step rather than the interval between logged rows. The analysis integrates $\exp(\beta V)$ on the actual `step` axis up to the first target hit, so nonuniform output intervals are handled explicitly. Interpret the result kinetically only after verifying that the transition region is unbiased, source/target boundary tests pass, trajectories are independent, and enough target events were observed.

## 4. CVOnly, FFS, and PathSampling

### 4.1 CVOnly: an unbiased CV logger

`CVOnlyProcedure` implements only `_cal_cv(pos, cell, side_array)`. It returns `cv_now` and fixed zero scalar `bias`, zero `(N,3)` `forces`, and zero nine-component `virial`. Run it through `GASMD model.pt GAScfg.yaml` as a zero-bias CV logger, not as a MetaD driver or a path monitor.

Use it to test whether a CV separates states, annotate existing trajectories, compare structures, or log CVs in unbiased MD. For per-atom `(N,)` or `(N,F)` output, record `level: atom`; for a fixed structure vector, record `level: structure`, unit, component order, and reducer.

Example offline trajectory annotation:

```text
python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py \
  simulation/GASCVModel.pt results/trajectory.xyz \
  --output analysis/annotated.extxyz --csv analysis/cv.csv \
  --plot analysis/cv-time.png --cutoff <neighbor_rc> --attach structure
```

The script constructs directed ASE neighbours frame by frame, extracts `cv_now` (or a monitor `commitor`), and checks atom count, species/order, stable shape, and finite values. `--attach atom` versus `--attach structure` is a scientific choice that cannot reliably be inferred from a one-dimensional length-`N` result.

### 4.2 PathSampling and FFS: a separate monitor ABI

Path sampling and forward-flux sampling subclass `TorchPathSampling` and implement `_cal_commitor(pos, cell, side_array)`. They are not aliases for `CVOnlyProcedure` and do not consume MetaD history. A monitor must return:

| Output key | Requirement |
| --- | --- |
| `commitor` | A fixed-length one-dimensional `float64` tensor with length exactly `GAScfg.yaml:cv_size`. The misspelling is fixed by the deployed C++ ABI. |
| `status` | A tensor convertible to one scalar integer describing the current state. |

The route lines are `PathSampling model.pt GAScfg.yaml` and `FFSampling model.pt GAScfg.yaml`. Monitor `GASCVlog.txt` rows are `status, commitor_0, ...`; the terminal frame can be duplicated if it also hits the log interval.

Scientifically, PathSampling uses a committor/state table to identify basins and transition paths. FFS uses ordered interfaces to track rare-event flux from A to B. In either case, freeze a status truth table in the build script or task YAML, for example `-1=basin A, 0=transition, 1=basin B`, then test structures in every basin, at every boundary, and with perturbations on either side.

> Historical monitor contracts recorded Path/FFS C++ overload, `target_stage` parsing and nonzero-status termination issues. Those records do not prove that later revisions retain the same defects. Before production FFS, inspect the actual target branch and commit, then run a small job on that exact GPU-Sampling build and verify stopping steps and log columns; a Python unit test alone is insufficient.

### 4.3 Common task layout and checks

Create a task with:

```text
python agents/skills/pygas-manage-workspace/scripts/manage_workspace.py init <task> \
  --structure <structure.xyz> --workspace workspace --mode bias|cvonly|path|ffs|opes \
  --cv-size <D> --neighbor-rc <rc> --max-neighbors <K>
```

It creates `input/`, `simulation/`, `results/`, `analysis/`, and `task.yaml`, and writes a mode-correct `GAScfg.yaml` and `run.in.snippet`. Then validate the selected `.pt`/`.pt2` deployment artifact with a representative structure; completing a build script is not sufficient. Choose `max_neighbors` with a measured density safety margin: neighbour or OPES kernel-capacity exhaustion is an explicit hard failure, and the failed trajectory must not be analyzed.

Publishable project Skills live in `agents/skills/` and ship in both the wheel and sdist. `.agents/` and `.codex/` are for private development Skills. To locate the helper scripts in a wheel installation, run `python -c "from importlib.metadata import distribution; print(distribution('pygas').locate_file('agents/skills'))"`. Before using a Skill from a development branch, check that the selected implementation provides its required APIs.

Execute the requested stage: standalone `pygas compile` completes selected artifacts and exporter self-checks as described in Section 5.4, with deployment stages orchestrated separately; model construction needs save/reload and representative contract checks; offline annotation needs actual-output verification; a GPUMD handoff also needs configuration/run-line auditing. Execution, restart, deployment-readiness or scientific-equivalence claims require the corresponding target-build and runtime checks. Workspace creation or a prepared handoff does not automatically run MD, submit cluster jobs, reconstruct an FES or claim convergence. Development changes still require relevant local functional/GPU regression, cross-backend restart and performance/memory gates; ordinary single-backend use does not automatically invoke the entire development matrix.

Reuse and record scientific choices already supplied for the task; clarify only unresolved or conflicting choices that change scientific meaning. Replacing existing scientific properties requires explicit authorization; an `--overwrite` flag alone is not authorization. Preserve existing data and use a noncolliding output when that satisfies the request. Full v2 workflows retain the dual-artifact default, while explicit single-format tasks retain their requested formats; a selected `.pt2` failure must not silently switch to `.pt`. Report checks as `passed`, `failed`, `blocked` or `not_run`, and do not claim a full validated deployment while required evidence is missing. FES reconstruction and convergence assessment are separate deliverables; local stability does not prove a global FES.

`cv_storage_interval`, `cv_change_interval` and `cv_log_interval` must be positive; `debug_interval=0` disables debugging. The target implementation permits `opes_state_interval=0` to disable periodic state saves, but an exact-restart deliverable still needs a positive interval paired with `dump_restart` and deterministic continuation validation.

## 5. Graph workflow editor (graph-gui)

### 5.1 Start and global settings

Install the wheel with `python -m pip install PATH_TO_WHEEL`, or run `python -m pip install -e .` from a source checkout. Launch the editor from your task's working directory.

```text
pygas gui --open
```

This opens the local graph editor; the legacy form builder remains at `/builder`. The header’s **Language** menu switches Chinese and English while retaining the word `Language` in both locales. The rounded switch toggles light/dark appearance.

Use **Global configuration** to set the repository directory, work root, workspace, task name, structure path, neighbour cutoff/capacity, and output paths. With the wheel's bundled resources, the work root defaults to `workspace/` under the launch directory. With a source checkout, it defaults to `workspace/` under the selected repository. The workspace defaults to the work root and may instead be its child. On Windows, choose folders with **Browse**. Configuration generation and post-build model validation use the bundled helper scripts, with outputs written under `workspace/<task>/`.

### 5.2 Build a graph, connect it, and generate files

Click palette cards to add `Inputs`, `Neighbor`, `CV`, `Switch`, `Reduce`, `Bias`, and `Outputs` nodes. `Inputs` and `Outputs` are recoverable Flow nodes: add them again from Flow if they are deleted. A `metad` graph needs one Bias node; `cvonly` and `opes` graphs reject legacy Bias nodes. In `opes` mode, edit an explicit `settings.opes` mapping in global configuration; the editor renders an `OPESProcedure` model and the independent `OPES` run line. Every mode requires exactly one Inputs, Outputs, and Neighbor node.

Click an output port to start a connection; a dashed line follows the pointer. Click a compatible input port to finish it. Click a node to edit its layer and parameters. Click an edge to inspect source/target and port types in the right panel and disconnect it there. Deleting a node removes attached edges; Escape cancels a pending connection. Drag the bottom canvas to inspect a large workflow; edges have a wider hit target than their visible line.

The graph compiler derives the final `cv_size` from CV output metadata rather than counting links into Collect. For example, a directly collected `CellParam6d` contributes six components, while a Reduce node always contributes one. Atom- or edge-dependent dynamic outputs must pass through Reduce; record a positive integer `output_size` on a workflow node only when its fixed shape is known explicitly.

Suggested sequence:

1. Set the structure path and essential parameters, then connect a complete path from Inputs to Outputs.
2. **Save** the portable `workflow.yaml`; it also writes a readable `workflow.md`.
3. Use **Generate** to inspect the static `simulation/build_model.py` rendered from the graph.
4. Use **Build** to create `.pt` and automatically perform one contract validation. Still make a minimal run on the target CUDA/libtorch/GPUMD environment.

Every task contains:

| File | Purpose |
| --- | --- |
| `workflow.yaml` | Canonical editable graph/parameter source, suitable for sharing and version control. |
| `workflow.md` | Rendered summary of nodes, edges, and settings. |
| `simulation/build_model.py` | Reviewable build script rendered from the graph. |
| `simulation/GASCVModel.pt` | TorchScript artifact for GPUMD. |
| `simulation/GASCVModel.pt2` | Optional workflow-v2 Linux/CUDA AOTInductor package. |
| `simulation/GASCVModel.manifest.json` | Bundle ABI, science parameters, dynamic ranges, environment, and hashes. |
| `simulation/GAScfg.yaml` | Configuration consistent with CV dimension, neighbour list, and route. |
| `simulation/run.in.snippet` | Mode-correct line to insert into a real `run.in`. |

You may edit `workflow.yaml` outside the UI, then use **Load YAML** to read and redraw it. Keep machine-specific absolute paths out of shared YAML: the editor saves task-relative output paths. The generated script is a rendering of YAML, so change YAML and regenerate for maintainable updates.

### 5.3 Download a complete graph and import local YAML

At the top of **Global configuration**, **Download full YAML** downloads `workflow.yaml`; **Import local YAML** restores a selected file. These actions exchange graph data only, preserving v1/v2, complete settings, nodes and parameters, edge order, and metadata. They require no local structure and create no tasks, scripts, configurations, or models. Existing server-path **Load YAML**, **Save**, **Generate**, and **Build** remain the local handoff workflow with their structure/workspace requirements.

Global configuration also exposes `dtype_expr`, `device_expr`, `max_cv_nums`, `cast_history_internal_dtype`, and `settings.scientific_metadata` JSON. OPES exposes `opes_kernel_capacity` and complete `settings.opes` JSON. Absent fields retain previous defaults. Downloading YAML does not package its referenced structures or files.

### 5.4 Compile YAML on the current node

Carry the YAML, structure, existing `GAScfg.yaml`, and references to the already allocated node. Install pyGAS in the target PyTorch environment and run:

```text
pygas compile CV.yaml
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --device cpu
pygas compile CV.yaml -m model.xyz -c GAScfg.yaml --pt compatibility.pt --pt2 fast.pt2 --device cuda:0
```

The first command reads **calling-directory** `model.xyz/GAScfg.yaml` and generates only that directory's `GASCVModel.pt`. `-m/-c` override inputs; `--pt/--pt2` select exact formats and paths, including different names. CLI relative paths use the calling directory; graph dependencies use the YAML directory. A `.pt`-only build without `--device` retains the graph's device; `--pt2` defaults to CUDA. `--device` overrides either choice. The CUDA default is a deployment binding, not a change to CV science; the report records `original_device_expr` and the effective device separately. Existing outputs require `--overwrite`; do not compile concurrently to the same paths.

| Output | Meaning |
| --- | --- |
| Selected `.pt/.pt2` | Unselected formats are not generated. |
| Each output's matching-stem `.manifest.json` | ABI, environment, scientific metadata, and hashes; keep `.pt2` paired with it. |
| `<primary-stem>.build.py` | Complete rendered class and export entry point, independently rerunnable with unchanged input hashes. |
| `<primary-stem>.compile.json` | Actual inputs, overrides, dependencies, and outputs. |

The primary output is `.pt2` when selected and `.pt` otherwise. The source and compile records sit beside it. The report's `pygas_*` source entries record frozen hashes for `pygas/base/*.py`, the compiler, the renderer, and the component catalog. Recompile from YAML after changing inputs, dependencies, or project implementation.

Structure N and graph CV dimension must match GAScfg `n_atoms/cv_size`. Explicit cutoff, `max_neighbors`, `max_cv_nums`, or OPES capacity conflicts are hard errors. Legacy v1 `history_size` is a self-check example and is not a capacity conflict. For v2 without explicit `max_cv_nums`, `history_size` is a capacity alias and must match GAScfg; otherwise absent capacity uses GAScfg. External ABI remains float64 while declared internal float32 is preserved. `EnvSim.atoms_path` binds to the selected structure; carry `ref_path` and other references. A dynamic `EnvSim.ref_path` that cannot be resolved as a literal requires `settings.dependencies` or compilation is refused. Other hidden file reads in arbitrary expressions cannot be discovered generally; users must declare them completely. Preserve atom order and chemical atomic numbers rather than substituting potential type indices.

For example, record dependencies in YAML:

```yaml
settings:
  dependencies:
    - EnvSimReferences.xyz
    - reference_weights.npy
```

`--pt2` requires the project's current Linux/CUDA/PyTorch 2.13.0 stack and matching CUDA, C++ ABI, and GPU compute capability; production loading additionally requires matching LibTorch. Environment errors and AOTI requests for stateful MetaD caches/neighbor lists/grids fail without `.pt` fallback. Select `--pt` when the compatibility artifact is sufficient.

`compile` handles graph/model compilation and necessary exporter self-checks. It does not rewrite YAML/GAScfg, open SSH connections, submit LSF jobs, run MD, or invoke an external deployment validator. The [pygas-workflow](../agents/skills/pygas-workflow/SKILL.md) skill and agent orchestrate a full workflow; humans can independently run compilation, contract checks, configuration preparation, and GPUMD. Compilation success does not establish deployment or production sampling.

### 5.5 Troubleshooting order

1. Graph validation fails: confirm one Inputs/Neighbor/Outputs, complete compatible port connections, no legacy Bias in CVOnly/OPES, a Bias in MetaD, and explicit dimension-matched OPES sigma and periodic bounds.
2. Build fails: inspect layer parameters, atom groups, and reducer; make the final `cv_size` agree with every `sigma/scale/cv_wrap` length.
3. Contract validation fails: inspect the saved `.pt`, structure atom count/order, invertible cell, cutoff coverage, and output shape.
4. Only GPUMD fails: inspect CUDA/libtorch compatibility, the real neighbour list, `max_neighbors`, `GAScfg.yaml` intervals, and the `run.in` route. CPU success does not prove deployed success.

## Pre-handoff checklist

- Save the build script, `workflow.yaml`, task manifest, and final `.pt`; reload and validate the saved model.
- Record CV names, component order, units, atom groups, periodicity, neighbour settings, bias/wall parameters, and FES grid.
- For OPES, retain the complete `OPES_STATE.pt`; never treat `OPES_KERNELS` as an exact restart. Report ESS and block convergence for reweighting, and basin/excluded-region truth tables plus successful-event count for flooding.
- Keep `simulation/GAScfg.yaml`, `results/run.in.snippet`, logs, and analysis in the task directory; do not put real calculation data in repository root.
- Verify a minimal GPU-Sampling run before production, and report coverage and known limits for FES or FFS conclusions.
