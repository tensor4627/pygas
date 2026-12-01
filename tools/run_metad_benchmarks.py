"""Compatibility module for :mod:`pygas.tools.run_metad_benchmarks`."""

import sys
from importlib import import_module

if __name__ == "__main__":
    if not __package__:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pygas.tools.run_metad_benchmarks import main

    raise SystemExit(main())

sys.modules[__name__] = import_module("pygas.tools.run_metad_benchmarks")
