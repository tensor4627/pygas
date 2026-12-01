"""Compatibility module for :mod:`pygas.base.combine`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("pygas.base.combine")
