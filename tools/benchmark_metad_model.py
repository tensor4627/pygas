"""Compatibility module for :mod:`pygas.tools.benchmark_metad_model`."""

import sys
from importlib import import_module

if __name__ == "__main__":
    if not __package__:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pygas.tools.benchmark_metad_model import main

    raise SystemExit(main())

sys.modules[__name__] = import_module("pygas.tools.benchmark_metad_model")
