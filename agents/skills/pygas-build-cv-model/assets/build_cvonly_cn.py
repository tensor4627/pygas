"""Minimal CV-only coordination template; replace every scientific choice."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from base import CVOnlyProcedure, CoordNum, LessThanCubic, PCVectorLB


class CoordinationCVOnly(CVOnlyProcedure):
    def __init__(self, n_atoms: int, per_atom: bool):
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        self.per_atom = per_atom
        self.cv_dim = n_atoms if per_atom else 1

    def _cal_cv(self, pos, cell, side_array):
        vectors = self.neighbor(pos, cell, side_array)
        values = self.coordination(vectors, side_array)
        if self.per_atom:
            return values
        return values.mean().reshape(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--level", choices=("structure", "atom"), default="structure")
    args = parser.parse_args()

    model = CoordinationCVOnly(len(read(args.structure)), per_atom=args.level == "atom")
    scripted = torch.jit.script(model.to(device="cpu", dtype=torch.double).eval())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
