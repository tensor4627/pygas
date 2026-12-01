---
name: pygas-workflow
description: Route complete pyGAS workflows across CV design, Python model construction, PyDyn integration, TorchScript/AOTInductor export, MetaD, OPES, monitors, GPU-Sampling, trajectory analysis, and reweighting. Use for broad or mixed requests when the specialized route is unclear.
---

# Route pyGAS Workflows

## Artifact policy

Workflow v1 remains TorchScript-only and keeps its existing `.pt` behavior. New full v2 workflows default to `artifact_formats: [torchscript, aoti]`; `export_model_bundle` adds `.pt2` and a manifest without changing the legacy dictionary ABI. The standalone `pygas compile` instead defaults to `.pt` and respects explicit output flags. A `.pt2` is a Linux/CUDA deployment binary; require exact PyTorch/LibTorch base version, CUDA major/minor, C++ ABI, compute capability, dtype, dimensions, and declared ranges. Never silently fall back after an AOTI validation error. Keep a requested sibling `.pt` as the portable compatibility artifact; do not generate unrequested formats for a compilation-only task.

Preserve explicitly requested formats. The dual default applies to full v2 workflows, not every inspection, offline analysis or explicitly single-format build. If a required AOTI stage is unavailable, finish independent work and report that stage as blocked; do not call the requested dual-format deliverable complete.

## Portable skills and implementation requirements

Use `agents/skills/` from the source tree, sdist, or installed wheel for the selected implementation. These skills and their Python assets use the canonical `pygas.*` namespace provided by pyGAS 0.2.0 and later. For an older checkout, use the skills shipped with that revision. Private development procedures belong in ignored machine-local directories. Declare the implementation capabilities required by a Skill developed on `dev` and release it with the implementation that provides them.

Check the selected checkout or installed implementation before using `OPESProcedure` or `export_model_bundle`; older releases may lack one or both. Record the revision/capabilities used rather than inferring compatibility from a branch name or this workstation. An unavailable capability blocks its route, while independent supported work can continue. For graph compilation, check that the selected implementation provides the `pygas compile` command and `pygas.tools.compile_workflow.compile_workflow`; use `$pygas-compile-workflow` without adding external deployment steps to compilation.

Keep the source structure and each model definition reproducible through its selected workflow. Read [references/workflow-map.md](references/workflow-map.md) before choosing a route.

## Establish scope

1. Locate `pygas/base/`, `pygas/entrypoints/`, and `agents/skills/` under the selected source or installation root. Use `python -c "from pygas.resources import SKILLS_ROOT; print(SKILLS_ROOT)"` to locate the bundled scripts and invoke them by their installed paths.
2. Preserve the user's branch and unrelated changes. Keep portable project skills under `agents/skills`; never install or copy them globally unless explicitly asked. Create calculation artifacts with `$pygas-manage-workspace` under gitignored `workspace/<task>/`.
3. For a GPUMD handoff, use read-only source inspection of the GPU-Sampling revision selected for the target. Record its branch, commit, inspection date, relevant paths, and dirty-worktree impact.
4. Record the structure or trajectory path, atom order, units, PBC/cell, neighbor cutoff, CV formula and reduction, requested device/dtype, and desired artifact paths.
5. When a user designs the calculation in the visual workflow editor, treat `workspace/<task>/workflow.yaml` as the canonical editable graph and `workflow.md` as its human/agent-readable rendering. After any YAML change, reload/regenerate the graph build script; do not patch generated Python and assume the graph remains in sync.

Reuse choices and authorization from the session and traceable task files. Ask only for unresolved or conflicting scientific definitions, and continue work that does not depend on the answer. Skill routing itself requires no additional confirmation. Technical defaults that preserve scientific meaning may be recorded; illustrative scientific values may be chosen when the user delegates an example design.

## Select the route

- Compile a saved graph YAML on the current node: use `$pygas-compile-workflow`. Stop after the requested compilation/exporter self-checks unless the user also asked for a deployment or simulation handoff; compilation does not submit remote jobs or run MD.
- Build a live Python model with `pygas.build_model(workflow, atoms=atoms)` from a trusted graph YAML or mapping. For PyDyn use a compatible host with its `sampling` extra and `pygas.integrations.pydyn.PyGASForceModel`. Select `backend="eager"` for direct Python execution. Model objects default to in-memory TorchScript for compatibility.

- Build MetaD, WTMetaD, walls, or umbrella bias: use `$pygas-build-bias-model`, then `$pygas-check-gpumd-contract`.
- Build PLUMED-style OPES_METAD, OPES_METAD_EXPLORE, or OPES flooding: use `$pygas-opes`, then `$pygas-check-gpumd-contract --mode opes`.
- Build a zero-bias CV-only model for offline analysis or GPUMD CV logging: use `$pygas-build-cv-model`, then `$pygas-check-gpumd-contract`.
- Build a path-sampling or forward-flux stopping model: use `$pygas-build-monitor-model`, then `$pygas-check-gpumd-contract`.
- Compute CVs for an existing trajectory and attach them to structures or atoms: use `$pygas-analyze-trajectory`; first use `$pygas-build-cv-model` when no compatible `.pt` exists.
- Reconstruct WTMetaD rbias or a free-energy surface: use `$pygas-reweight-metad`.
- Reweight OPES or analyze flooding first-passage data: use `$pygas-opes` and the `pygas opes-reweight` / `pygas opes-flooding` commands.
- For a full simulation handoff, execute the build and contract routes; include execution or analysis when part of the requested deliverable or required for its claims. A prepared handoff alone does not authorize MD or scheduler submission.

## Enforce closure

For a compilation-only task, complete the selected artifacts and exporter self-checks under $pygas-compile-workflow; do not add a deployment validator, configuration rewrite, MD or submission to that command. The following model/handoff checks apply to separately requested stages.

Close the requested stage. An inspection or source-only draft records findings and unexecuted checks. For a Python object build, instantiate the model and evaluate representative inputs on the requested route. An artifact build requires the selected export, saved-artifact reload and representative ABI/scientific checks. Offline analysis validates its selected artifact and actual output. A GPUMD handoff requires config and run-line auditing. Execution and production-readiness claims require the applicable target-build smoke and runtime checks.

For a GPUMD handoff, require all applicable checks:

1. Instantiate and `torch.jit.script` the model when TorchScript is part of the requested bundle; never use tracing for data-dependent CV logic.
2. Save and reload the selected artifacts, including `.pt` for a TorchScript or default dual bundle, then run them on a representative structure with a real cutoff neighbor list. Apply AOTI manifest/toolchain and parity gates when `.pt2` is requested.
3. Check finite values, exact output keys and shapes, `cv_size`, atom count, float64 GPUMD inputs, and scalar bias/status semantics.
4. Compare at least one CV against an independently understandable structure or limiting case.
5. Generate or audit `GAScfg.yaml` and the `run.in` sampling line against the deployed GPU-Sampling interface.
6. Return the artifacts and results required by the requested stage, commands, task workspace location and explicit scientific assumptions. Distinguish `passed`, `failed`, `blocked` and `not_run` checks; do not report the full deliverable complete while a required stage is missing.

For development changes, retain relevant local functional/GPU regression, cross-backend restart, and deployment performance/memory gates. Four-way eager/`.pt`/Python `.pt2`/independent C++ `.pt2` comparison applies to dual-backend delivery, AOTI deployment and related exporter/ABI/loader changes. It is not an extra prerequisite for ordinary single-backend use. Requested scientific equivalence or convergence claims keep their independent validation requirements.

Never invent a CV reducer, atom group, unit conversion, periodic wrap, phase boundary, or umbrella convention silently. Make a reversible default only when it does not change the scientific meaning; otherwise request the missing definition.
