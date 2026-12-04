"""Model building, execution, and deployment for enhanced sampling."""

from __future__ import annotations

from typing import Any

__all__ = ["ArtifactRunner", "build_model", "export_model_bundle"]


def __getattr__(name: str) -> Any:
    if name == "build_model":
        from pygas._build import build_model

        globals()[name] = build_model
        return build_model
    if name in {"ArtifactRunner", "export_model_bundle"}:
        from pygas.base import artifact

        member = getattr(artifact, name)
        globals()[name] = member
        return member
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
