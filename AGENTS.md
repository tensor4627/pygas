# pyGAS agent guide

Use the portable project skills in `agents/skills` for pyGAS work. Start broad or mixed requests with `$pygas-workflow`; it routes to the specialised build, validation, trajectory, and reweighting skills. Keep `.agents/` for private, machine-local development skills only; it is deliberately gitignored and must not be used for portable project instructions.

Keep each real calculation in `workspace/<task>/`. This directory is deliberately gitignored: it may contain structures, TorchScript models, GPUMD logs, and analysis results. Use `$pygas-manage-workspace` to initialise the layout instead of putting calculation artifacts in the repository root.

For every GPUMD handoff, save the build source, load the saved `.pt`, run `$pygas-check-gpumd-contract` on a representative structure, then create `GAScfg.yaml` and the matching `run.in` snippet. Do not silently choose CV definitions, atom groups, units, periodic conventions, neighbour cutoffs, or FES grids; request or record those scientific choices.

Put trajectory annotation and CV-time outputs in `analysis/`, raw GPUMD outputs in `results/`, and simulation inputs in `simulation/`. Preserve the task's atom order and source structure throughout.

`pygas compile` owns only graph/model compilation and exporter self-checks; it does not rewrite input YAML/GAScfg, run a deployment validator or MD, or submit jobs. Use `$pygas-compile-workflow` for compilation-only requests and skills/agents to orchestrate separately runnable workflow steps.

## Documentation maintenance

The beginner manuals are `manual/pyGAS_User_Guide_CN.md` and `manual/pyGAS_User_Guide_EN.md`. Before committing a user-requested functional update, synchronize every user-visible usable change—its workflow, generated files, command-line entry points, and limitations—into both manuals. Check the text against the implementation, keep the translations aligned, and remove superseded or unnecessary wording before the commit.

The repository-wide developer document is `manual/DEVELOPER_GUIDE_CN.md`. For every code-change task, review and update its affected architecture, module, API/tensor/state contract, workflow, deployment, extension, test-evidence, and limitation sections before handoff or commit. Keep it about the whole repository, not just the latest migration. Distinguish implementation, historical validation, and unverified requirements; do not invent a new passing test result from an old report. If a change has no developer-document impact, explicitly record that conclusion in the handoff.

Keep GPU-Sampling interfaces in a dedicated chapter of the developer document. Whenever updating that chapter or related integration code, inspect the actual sibling GPUMD source on the user-designated branch (currently `GPU-Sampling-dev`, unless the user explicitly changes it). Record the checked branch, commit, date, relevant paths, and whether uncommitted changes affect the evidence. Do not substitute another branch or historical report silently. Use read-only branch inspection when possible; do not switch, modify, merge, or clean the sibling worktree just to update documentation. If the designated branch is unavailable, mark verification pending and ask for its location. Preserve `FFS_src/FFS_WORKFLOW_MANUAL.md` and `FFS_src/remote-runner/` user changes.
