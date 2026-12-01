"""Compatibility module for :mod:`pygas.base.analysis`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pygas.base.analysis")
