"""Minimal two-basin path-monitor template; replace scientific choices."""

import argparse
from pathlib import Path
import sys

import torch
from ase.io import read

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from base import CoordNum, LessThanCubic, PCVectorLB, TorchPathSampling


class CoordinationPathMonitor(TorchPathSampling):
    def __init__(self, n_atoms: int, basin_a_max: float, basin_b_min: float):
        super().__init__({})
        self.neighbor = PCVectorLB()
        self.coordination = CoordNum(n_atoms, LessThanCubic(d0=2.0, dmax=2.5))
        self.basin_a_max = basin_a_max
        self.basin_b_min = basin_b_min
        self.cv_dim = 1

    def _cal_commitor(self, pos, cell, side_array):
        vectors = self.neighbor(pos, cell, side_array)
        commitor = self.coordination(vectors, side_array).mean().reshape(1)
        zero = torch.zeros((), device=pos.device, dtype=torch.int64)
        minus_one = -torch.ones((), device=pos.device, dtype=torch.int64)
        plus_one = torch.ones((), device=pos.device, dtype=torch.int64)
        status = torch.where(commitor[0] <= self.basin_a_max, minus_one, zero)
        status = torch.where(commitor[0] >= self.basin_b_min, plus_one, status)
        return status, commitor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("structure")
    parser.add_argument("output")
    parser.add_argument("--basin-a-max", type=float, required=True)
    parser.add_argument("--basin-b-min", type=float, required=True)
    args = parser.parse_args()

    if args.basin_a_max >= args.basin_b_min:
        raise ValueError("basin-a-max must be smaller than basin-b-min")
    model = CoordinationPathMonitor(len(read(args.structure)), args.basin_a_max, args.basin_b_min)
    scripted = torch.jit.script(model.to(device="cpu", dtype=torch.double).eval())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(output))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
