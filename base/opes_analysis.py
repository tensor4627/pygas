"""Compatibility module for :mod:`pygas.base.opes_analysis`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pygas.base.opes_analysis")
