#!/usr/bin/env python3
"""pygas command-line entrypoint."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _open_browser(url: str) -> None:
    # Prefer Windows default browser from WSL when available.
    if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
        try:
            subprocess.Popen(["explorer.exe", url])
            return
        except Exception:
            pass
    webbrowser.open(url)


def _run_gui(args: argparse.Namespace) -> int:
    repo_root = _repo_root()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Let GUI server use caller's current working directory as default work_root.
    os.chdir(Path.cwd())

    from tools.cv_bias_gui_server import main as gui_main  # lazy import

    if args.open:
        url = f"http://{args.host}:{args.port}"

        def _delayed_open() -> None:
            time.sleep(1.0)
            _open_browser(url)

        threading.Thread(target=_delayed_open, daemon=True).start()

    argv = ["cv_bias_gui_server.py", "--host", args.host, "--port", str(args.port)]
    old_argv = sys.argv
    try:
        sys.argv = argv
        gui_main()
    finally:
        sys.argv = old_argv
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pygas", description="pyGAS command line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gui = sub.add_parser("gui", help="Start the CV/Bias web GUI")
    p_gui.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_gui.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    p_gui.add_argument("--open", action="store_true", help="Open GUI URL in browser after startup")
    p_gui.set_defaults(func=_run_gui)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
