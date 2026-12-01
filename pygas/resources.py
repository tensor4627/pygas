"""Locations shared by source checkouts and wheel installations."""

from pathlib import Path

INSTALL_ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = INSTALL_ROOT / "agents" / "skills"
