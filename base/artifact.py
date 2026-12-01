"""Compatibility module for :mod:`pygas.base.artifact`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pygas.base.artifact")
