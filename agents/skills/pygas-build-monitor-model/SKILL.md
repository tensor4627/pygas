---
name: pygas-build-monitor-model
description: Build and validate pyGAS TorchScript monitor models for GPUMD path sampling and forward-flux sampling. Use when defining committor CVs, basin or stage status rules, `TorchPathSampling` subclasses, `PathSampling` or `FFSampling` `.pt` files, monitor output schemas, or debugging stopping behavior and `GASCVlog.txt`.
---

# Build a pyGAS Monitor Model

Read [references/monitor-contract.md](references/monitor-contract.md), then adapt the template in `assets/`. Treat monitor models as a separate ABI from bias and offline-CV models.

## Define the scientific state machine

Document each `commitor` component, unit, atom group, reducer, phase boundary, boundary inclusivity, and scalar `status` code. Preserve the deployed misspelling `commitor` in the output dictionary.

Do not infer stage semantics from a desired FFS algorithm. Verify the exact sibling GPUMD `GPU-Sampling` revision: its current Path/FFS overload routing and `target_stage` parsing are inconsistent, and the common path stops on nonzero status.

## Build the model

1. Subclass `TorchPathSampling` and implement `_cal_commitor(pos, cell, side_array)`.
2. Return scalar status and a one-dimensional fixed-length float64 `commitor` tensor.
3. Keep the model free of MetaD history keys and bias outputs.
4. Register atom indices, atomic numbers, references, thresholds, and scale tensors as buffers.
5. Script, save, reload, and run the model on representative structures from every basin and at every boundary.

## Close the route

Use `$pygas-check-gpumd-contract --mode monitor`. Verify exact keys, scalar status, `commitor.numel() == GAScfg.yaml:cv_size`, finite values, atom order, neighbor coverage, and the full status truth table. Generate the correct `PathSampling model.pt GAScfg.yaml` or `FFSampling model.pt GAScfg.yaml` line.

Return the build script, `.pt`, state table, CV order/units, config, run line, validation result, and deployed C++ limitations.
