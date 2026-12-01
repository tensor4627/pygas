# pyGAS workflow map

## Workflow versions and deployment

- v1 is immutable TorchScript behavior: build/load `.pt`, dictionary ABI, and existing `run.in` stay unchanged.
- v2 may generate `.pt`, `.pt2`, and `GASCVModel.manifest.json` atomically. `deployment_backend` selects which artifact appears in the run line; it does not delete the sibling.
- CUDA 11.8 remains a supported TorchScript environment. PyTorch 2.13 has an official cu129 build but no cu118 build, so CUDA 12.9 is the primary AOTI stack. Other CUDA builds are allowed when Python and LibTorch match exactly.
- AOTI packages are not portable across PyTorch base version, CUDA major/minor, C++ ABI, device compute capability, or declared shape/capacity constraints.

## Independent graph compilation and exchange

Use `$pygas-compile-workflow` for `pygas compile CV.yaml`. The command reads calling-directory model.xyz/GAScfg.yaml unless `-m/-c` override them; no output flag means only GASCVModel.pt, and explicit `--pt/--pt2` select formats and exact paths. It keeps graph science, atom order and input files intact and records effective capacities/dependencies. Graph references are relative to the YAML directory. It performs only compilation/exporter self-checks, without SSH, a scheduler, deployment validation, or MD; full handoffs continue with separately runnable skills below.

The GUI's **Download full YAML** / **Import local YAML** actions exchange the complete v1/v2 graph, parameters, edge order and metadata without requiring structures or creating tasks. Carry referenced files separately. Existing server-path Save/Generate/Build remains a local handoff workflow.

## Python objects and PyDyn

`pygas.build_model(workflow, atoms=atoms)` binds a trusted graph to the supplied ASE structure and returns a live PyTorch model. This entry point also accepts an existing `nn.Module`. For PyDyn, use `pygas.runtime.SamplingConfig` and `pygas.integrations.pydyn.PyGASForceModel` with a compatible host. Set `backend="eager"` for direct CUDA Python model execution. The default object path compiles to TorchScript in memory. Set up `BiasedForceEvaluator` and the hook with the same bias instance. Static resident execution requires a qualifying `pairs_v1` TorchScript model and the matching PyDyn native host.

Use `pygas.tools.yaml_to_build` for maintained legacy `meta/settings/modules/pipeline` configurations. It renders static TorchScript build scripts for WTMetaD, MetaD, and AddForce. Full v1/v2 graph YAML uses the graph compiler above.

## Shared invariants

- Use the GPU-Sampling revision selected for the deployment target as the read-only interface reference. Record its commit, inspection date, and dirty-worktree impact. Check the deployed runtime separately. The sampling ABI supplies Cartesian positions in Angstrom, a row-vector `3 x 3` cell, a directed `M x 2` neighbor index tensor, and float64 CUDA tensors.
- The neighbor cutoff in `GAScfg.yaml` must cover every distance-dependent CV cutoff. Preserve atom order and chemical types used when the model was built.
- Bias models return `cv_now`, scalar `bias`, `N x 3` `forces`, and nine-component `virial`.
- Monitor models receive only `positions`, `cell`, and `side_array`; they return scalar integer-like `status` and one-dimensional `commitor`.
- `GASGaussian.txt` rows are `bias cv0 ... cvD`; `GASCVlog.txt` differs by route and must not be parsed by position without knowing the route.

## Route A: biased sampling

`structure + CV definition + bias parameters -> static build script -> .pt -> contract validation -> GAScfg.yaml + run.in -> GPUMD -> GASGaussian.txt/GASCVlog.txt -> reweighting`

Use `WTMetaDProcedure` when any selected bias consumes `bias_traj`. In the current Python API, ordinary Gaussian MetaD also exposes the three-argument bias signature, so generated models commonly use `WTMetaDProcedure` even though only WTMetaD uses the history bias values.

An umbrella centered at `c` is representable with `FlexibleWallBias` by setting `lb=ub=c`, `lk=uk=k`, zero steps, and zero growth. This yields `0.5*k*(s-c)^2` on either side; document that `k` follows CV units and energy in eV.

## Route B: path sampling and FFS

`structure + committor CV + basin/stage rules -> TorchPathSampling build script -> .pt -> monitor validation -> GAScfg.yaml + PathSampling/FFSampling line -> GPUMD -> status/commitor log + restart.xyz`

Validate stopping semantics against the deployed C++ branch. The current interface treats nonzero `status` as terminal in the common/default route; do not assume a richer multistage convention without checking the exact C++ revision.

## Route C: offline trajectory annotation

`trajectory + .pt + cutoff -> per-frame side_array -> model -> shape classification -> extxyz attachment + rectangular CSV`

Attach global CV components to `Atoms.info` and per-atom arrays to `Atoms.arrays`. Resolve ambiguous one-dimensional outputs explicitly with `--attach structure` or `--attach atom`.

## Route D: WTMetaD reconstruction

`WTMetaD .pt + GASGaussian.txt + fes.yaml -> GASrGaussian.txt + GASFES.txt + FES.png`

## Route E: independent OPES

`structure + ordered CVs + explicit OPES/flooding choices -> OPESProcedure build source -> .pt -> OPES contract validation -> OPES GAScfg + run.in -> GPU-Sampling OPES -> OPES_COLVAR/OPES_KERNELS/OPES_STATE.pt -> reweighted FES or flooding kinetics`

OPES does not use `cv_traj` or `bias_traj`. Its mutable compressed-kernel and normalization state is a separate ABI and must run through the `OPES` key, never `GASMD` or `MetaD`.

Check that the `.pt` contains exactly one chosen WT Gaussian module with `sigma`, `weight`, `scale`, `temp`, and `bias_factor`; pass `--bias-name` if several match.

## Stage boundaries and development validation

Independent graph compilation follows `$pygas-compile-workflow` and ends at the selected artifacts and exporter self-checks; it does not invoke the later deployment stages. The arrows describe possible workflows, not authorization to execute every stage. Model construction, offline annotation, FES reconstruction, prepared GPUMD handoff and an executed simulation have distinct completion conditions. Apply the scientific choices and checks needed by the requested stage; do not ask for an FES grid during a model-only build. Reuse recorded choices rather than asking again.

Keep local implementation regressions and full applicable deployment gates for development changes. Ordinary single-backend use does not require producing another backend; dual delivery and cross-backend claims do. A capability present on a development branch is usable only when the selected implementation actually provides it. Record missing required evidence without claiming deployment or scientific validation.
