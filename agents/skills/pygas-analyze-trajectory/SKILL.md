---
name: pygas-analyze-trajectory
description: Compute pyGAS CVs frame by frame from ASE trajectories using `.pt`, `.pt2`, or manifest artifacts, attach structure/per-atom results, and write reproducible extxyz/CSV comparisons. Use for offline CV, committor, metadata, or backend parity analysis.
---

# Analyze and Annotate a pyGAS Trajectory

## Artifact formats

Accept `.pt`, `.pt2`, or manifest input and execute the artifact selected by the task/manifest. For `.pt2`, read route, output order, dtype, CV level/units, and capacities from the manifest, and require the analysis host to match the recorded toolchain. Never substitute `.pt` after an AOTI load failure. Replay identical frames with both backends and record maximum component errors and hashes when backend parity is requested or when validating relevant runtime/CV changes; ordinary annotation does not require creating or running a sibling backend. Preserve both artifacts when delivering a new v2 bundle.

Read [references/trajectory-contract.md](references/trajectory-contract.md), then run `python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py` from the repository root. In a wheel installation, locate the script with `pygas.resources.SKILLS_ROOT` and use its absolute path.

## Run the analysis

Use `python agents/skills/pygas-analyze-trajectory/scripts/analyze_trajectory.py MODEL TRAJECTORY --output annotated.extxyz --csv cv.csv --plot cv-time.png --cutoff RC --attach structure|atom|auto`. Set `MODEL` to the selected artifact or manifest. Use `--device cuda` for a manifest and package that select AOTI, and `--kernel-capacity` for OPES, matching the AOTI manifest where applicable. Pass `--cv-size` when the model does not expose it. Supplying a `GASGaussian.txt` with `--history` evaluates every selected frame against that one history, so use the original simulation logs for a time series under the evolving production bias.

The script builds a directed ASE neighbor list per frame, extracts `cv_now` or `commitor`, attaches the result, and writes a rectangular CSV sidecar. Keep the original atom order. The script checks the atom-number sequence across frames, which cannot detect permutations of atoms of the same element. `--plot` renders flattened CVs against frame index. For OPES, annotation starts from empty state and advances on each selected frame; see the [trajectory contract](references/trajectory-contract.md#input-invariants) for interpreting its bias.

## Choose attachment level deliberately

- `structure`: flatten fixed-size output and write `PREFIX_0`, `PREFIX_1`, ... to `Atoms.info`.
- `atom`: require first dimension or flat length equal to atom count and write `PREFIX` to `Atoms.arrays`.
- `auto`: infers the attachment from shape and rejects a one-dimensional length-`N` output. When a manifest declares the output level, use it to choose `--attach structure` or `--attach atom`.

Overwrite an existing property only when the user has explicitly authorized replacing that property in this session; reuse that authorization without asking again. The `--overwrite` flag alone is not authorization. When replacement is not authorized, use a new noncolliding prefix/output if it satisfies the request; ask only when replacement is necessary. Preserve original frame metadata and report CV units separately; extxyz does not encode physical units.

## Verify the result

Read the written extxyz back with ASE. Check the actual output's frame count, atom order, property shape, finite values, and at least one analytically understandable frame. For periodic CVs compare a lattice-translated equivalent. Report any observed difference between ASE neighbor behavior and the checked GPUMD neighbor kernel, separating source findings from unrun GPU parity. Full CPU/CUDA and edge-case regression matrices apply to relevant implementation changes or requested validation; an ordinary offline annotation does not authorize an MD run or require an unrelated deployment environment.
