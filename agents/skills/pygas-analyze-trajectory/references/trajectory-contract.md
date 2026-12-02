# Trajectory annotation contract

## Artifact-aware replay

Resolve manifest input to its selected artifact. `.pt2` execution requires the recorded runtime stack; offline metadata inspection does not. Perform dual replay when requested or needed to validate relevant implementation changes, using identical atom order, cells, edges and history/state at every frame. Store backend, command, commits, hashes, tolerance, maximum component error, and requested timing/memory measurements in `reproduction.json`; do not compare trajectories produced from different evolving states as if they were fixed-frame inference. For ordinary annotation, record the selected artifact and actual-output checks without inventing a second-backend requirement.

## Input invariants

Every frame must keep the model's atom count, atomic-number order, and valid nonsingular cell for CVs that invert the cell. The default TorchScript path supplies directed ASE cutoff edges and lets the model recompute minimum-image vectors.

Bias and `CVOnlyProcedure` models receive empty history by default. A supplied
`GASGaussian.txt` is one fixed history for all frames in the annotation.
Stopping monitor models ignore the extra history keys. OPES initializes
an empty kernel state and advances it once for each selected frame, using
the output frame index as `opes_step`. It does not load an MD checkpoint.
Use the original `OPES_COLVAR` for the production OPES bias and reweighting,
especially when the trajectory was subsampled.

## Output levels

| Level | Accepted CV shape | extxyz location |
| --- | --- | --- |
| structure | Any fixed shape, flattened | `Atoms.info[PREFIX_i]` |
| atom | `(N,)` or `(N,F)` | `Atoms.arrays[PREFIX]` |

Shape alone cannot resolve a one-dimensional length-`N` structure vector
versus per-atom scalar. Set `--attach` explicitly for such outputs. The
manifest can record level, tensor shape, units, reducer, and component names
to guide that choice.

Common per-atom outputs are coordination, Q4/Q6, tetrahedrality, environment similarity, and NEP descriptors. Common structure outputs are global Q6, volume, cell parameters, torsions, pair-distance mean, pair entropy, and assembled CV vectors.

## Units and naming

The repository generally assumes Angstrom positions/cells and eV energies. Dimensionless order parameters remain unitless; torsions are radians; volume is Angstrom cubed before scale; pair entropy embeds the repository's eV/K Boltzmann constant. Record units outside extxyz.

Do not overwrite existing info/array keys without the user's explicit authorization to replace those properties. Reuse authorization already given in the session; `--overwrite` alone does not supply it. A new stable ASCII prefix/output can avoid collisions when scientifically equivalent to the requested deliverable. The CSV contains `frame`, flattened CV components, and scalar status or bias columns when the artifact returns them.

## Parity and failure cases

- For periodic CVs, compare a wrapped translation. Cover variable-cell behavior when the requested trajectory varies its cell or a relevant implementation change affects it.
- Reject changed species/order, missing cell where required, variable CV shapes, NaN/Inf, and property collisions.
- For changes to the analyzer, artifact runner, or selected CV implementation, test zero, one, and many frames; empty neighbor sets; CPU float64; and the target CUDA environment where applicable. For routine annotation, validate the requested frames and read back the actual output. Preserve target-GPU validation before claiming deployment parity; unavailable target evidence does not prevent completing an independently valid offline result.
- Some older CV implementations use inconsistent row/column cell conventions or hard-coded CUDA tensors. Validate each selected CV instead of assuming all layers are offline-safe.
