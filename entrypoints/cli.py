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

    # The GUI defaults task data to <repo>/workspace; global configuration can override it.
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


def _run_reweight(args: argparse.Namespace) -> int:
    if len(args.paths) == 1:
        gaussian_path = Path("GASGaussian.txt")
        fes_yaml_path = Path(args.paths[0])
    elif len(args.paths) == 2:
        gaussian_path = Path(args.paths[0])
        fes_yaml_path = Path(args.paths[1])
    else:
        raise SystemExit("Usage: pygas reweight MODEL.pt [GASGaussian.txt] fes.yaml")

    from base.analysis import run_wtmetad_reweight_from_files

    rbias, fes = run_wtmetad_reweight_from_files(
        pt_path=args.pt_path,
        gaussian_path=gaussian_path,
        fes_yaml_path=fes_yaml_path,
        rbias_path=args.rbias_out,
        fes_path=args.fes_out,
        png_path=args.png_out,
        device=args.device,
        bias_name=args.bias_name,
        rct_stride=args.rct_stride,
    )
    finite = int((fes.free_energy < float("inf")).sum())
    print(f"Wrote {args.rbias_out} ({rbias.rbias.shape[0]} nodes)")
    print(f"Wrote {args.fes_out} ({finite}/{fes.free_energy.size} finite grid points)")
    print(f"Wrote {args.png_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pygas", description="pyGAS command line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gui = sub.add_parser("gui", help="Start the CV workflow graph editor (legacy builder: /builder)")
    p_gui.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_gui.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    p_gui.add_argument("--open", action="store_true", help="Open GUI URL in browser after startup")
    p_gui.set_defaults(func=_run_gui)

    p_reweight = sub.add_parser("reweight", help="Build WTMetaD rbias and reweighted FES")
    p_reweight.add_argument("pt_path", help="TorchScript model containing WTMetaDGaussianBias/FFWTPDMetaDGaussianBias")
    p_reweight.add_argument(
        "paths",
        nargs="*",
        help="Either fes.yaml, or GASGaussian.txt fes.yaml. If GASGaussian.txt is omitted, ./GASGaussian.txt is used.",
    )
    p_reweight.add_argument("--rbias-out", default="GASrGaussian.txt", help="Output rbias node file")
    p_reweight.add_argument("--fes-out", default="GASFES.txt", help="Output flattened FES point file")
    p_reweight.add_argument("--png-out", default="FES.png", help="Output FES image")
    p_reweight.add_argument("--device", default="cpu", help="Torch device for reconstruction")
    p_reweight.add_argument("--bias-name", default=None, help="Bias submodule name if the pt file has multiple biases")
    p_reweight.add_argument("--rct-stride", type=int, default=None, help="Override rct_stride in fes.yaml")
    p_reweight.set_defaults(func=_run_reweight)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
