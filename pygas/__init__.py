"""Model building, execution, and deployment for enhanced sampling."""

from __future__ import annotations

from typing import Any

__all__ = ["build_model"]


def __getattr__(name: str) -> Any:
    if name == "build_model":
        from pygas.tools.build_model import build_model

        globals()[name] = build_model
        return build_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
