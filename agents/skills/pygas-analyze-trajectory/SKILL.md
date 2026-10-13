---
name: pygas-analyze-trajectory
description: Compute pyGAS CVs frame by frame from ASE trajectories using `.pt`, `.pt2`, or manifest artifacts, attach structure/per-atom results, and write reproducible extxyz/CSV comparisons. Use for offline CV, committor, metadata, or backend parity analysis.
---

# Analyze and Annotate a pyGAS Trajectory

## Artifact formats

Accept `.pt`, `.pt2`, or manifest input and execute the artifact selected by the task/manifest. For `.pt2`, read route, output order, dtype, CV level/units, and capacities from the manifest, and require the analysis host to match the recorded toolchain. Never substitute `.pt` after an AOTI load failure. Replay identical frames with both backends and record maximum component errors and hashes when backend parity is requested or when validating relevant runtime/CV changes; ordinary annotation does not require creating or running a sibling backend. Preserve both artifacts when delivering a new v2 bundle.

Read [references/trajectory-contract.md](references/trajectory-contract.md), then run `python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py` from the repository root with resolved task input/output paths.

## Run the analysis

Use `python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py MODEL.pt TRAJECTORY --output annotated.extxyz --csv cv.csv --plot cv-time.png --cutoff RC --attach structure|atom|auto` from the repository root, replacing `MODEL.pt` with the selected artifact/manifest. Pass `--cv-size` when the scripted model does not expose it and `--history GASGaussian.txt` only when reproducing history-dependent bias values. Reuse recorded CV/attachment choices; request missing definitions only when they affect scientific meaning.

The script builds a directed ASE neighbor list per frame, supplies the full pyGAS input dictionary, extracts `cv_now` or `commitor`, validates fixed atom count/species/order, classifies or enforces result level, attaches data, and writes a rectangular CSV sidecar. `--plot` renders the flattened CV components against frame index.

## Choose attachment level deliberately

- `structure`: flatten fixed-size output and write `PREFIX_0`, `PREFIX_1`, ... to `Atoms.info`.
- `atom`: require first dimension or flat length equal to atom count and write `PREFIX` to `Atoms.arrays`.
- `auto`: useful for unambiguous `(N,F)` versus small global vectors. A one-dimensional length-`N` output is scientifically ambiguous; prefer an explicit mode or manifest.

Overwrite an existing property only when the user has explicitly authorized replacing that property in this session; reuse that authorization without asking again. The `--overwrite` flag alone is not authorization. When replacement is not authorized, use a new noncolliding prefix/output if it satisfies the request; ask only when replacement is necessary. Preserve original frame metadata and report CV units separately; extxyz does not encode physical units.

## Verify the result

Read the written extxyz back with ASE. Check the actual output's frame count, atom order, property shape, finite values, and at least one analytically understandable frame. For periodic CVs compare a lattice-translated equivalent. Report any observed difference between ASE neighbor behavior and the checked GPUMD neighbor kernel, separating source findings from unrun GPU parity. Full CPU/CUDA and edge-case regression matrices apply to relevant implementation changes or requested validation; an ordinary offline annotation does not authorize an MD run or require an unrelated deployment environment.
