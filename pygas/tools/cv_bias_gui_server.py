#!/usr/bin/env python3
"""Serve the local pyGAS workflow graph editor and its API."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pygas.resources import INSTALL_ROOT
from pygas.tools.catalog import _science_dir, build_catalog
from pygas.tools.graph_workflow import (
    dump_workflow_yaml,
    load_workflow_yaml,
    normalized_graph,
    parse_workflow_yaml,
    render_workflow_script,
    save_workflow_yaml,
    validate_graph,
    workflow_markdown,
)

ROOT = INSTALL_ROOT
GRAPH_UI_PATH = Path(__file__).with_name("cv_bias_gui") / "graph.html"
DEFAULT_REPO_ROOT = ROOT
DEFAULT_WORK_ROOT = (ROOT if (ROOT / "pyproject.toml").is_file() else Path.cwd()) / "workspace"


def _resolve_repo_root(value: str | None) -> Path:
    candidate = (Path(value).expanduser().resolve() if value else DEFAULT_REPO_ROOT.resolve())
    _science_dir(candidate)
    return candidate


def _resolve_work_root(value: str | None, repo_root: Path | None = None) -> Path:
    """Keep wheel-installed resources separate from writable task data."""

    selected_root = repo_root.resolve() if repo_root else DEFAULT_REPO_ROOT
    default_root = DEFAULT_WORK_ROOT if selected_root == DEFAULT_REPO_ROOT else selected_root / "workspace"
    candidate = Path(value).expanduser().resolve() if value else default_root.resolve()
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _resolve_workspace_root(work_root: Path, value: str | None) -> Path:
    """Resolve the task container under the selected work root.

    A relative workspace is interpreted below ``work_root``.  Users can choose
    any absolute location by changing work_root first; keeping workspace inside
    it prevents graph configuration from writing task artifacts elsewhere.
    """

    root = work_root.resolve()
    raw = (value or "").strip()
    candidate = root if not raw else (Path(raw).expanduser() if Path(raw).is_absolute() else root / raw)
    workspace = candidate.resolve()
    if workspace != root and root not in workspace.parents:
        raise ValueError("workspace must be work root or a directory inside it.")
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _directory_picker_start(value: str | None) -> Path:
    """Choose an existing directory to focus when opening the native picker."""

    raw = (value or "").strip()
    candidate = (Path(raw).expanduser() if raw else DEFAULT_WORK_ROOT).resolve()
    while not candidate.is_dir() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate if candidate.is_dir() else DEFAULT_REPO_ROOT.resolve()


def _pick_directory(initial_dir: str | None, title: str) -> Path | None:
    """Show Windows' native directory picker in the local GUI process."""

    if not sys.platform.startswith("win"):
        raise RuntimeError("The native folder browser is currently available on Windows only.")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError("The installed Python runtime does not include tkinter.") from exc

    root: Any | None = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        selected = filedialog.askdirectory(
            parent=root,
            initialdir=str(_directory_picker_start(initial_dir)),
            title=title or "Select a folder",
            mustexist=True,
        )
    except tk.TclError as exc:
        raise RuntimeError(f"Could not open the native folder browser: {exc}") from exc
    finally:
        if root is not None:
            root.destroy()
    return Path(selected).resolve() if selected else None


def _validate_picked_directory(
    field: str,
    selected: Path,
    *,
    repo_dir: str | None = None,
    work_root: str | None = None,
) -> Path:
    """Apply the same directory boundaries to picker results as typed values."""

    candidate = selected.expanduser().resolve()
    if not candidate.is_dir():
        raise ValueError(f"Selected folder does not exist: {candidate}")
    if field == "repo_dir":
        return _resolve_repo_root(str(candidate))
    if field == "work_root":
        return candidate
    if field == "workspace":
        repo_root = _resolve_repo_root((repo_dir or "").strip() or None)
        root = _resolve_work_root((work_root or "").strip() or None, repo_root)
        if candidate != root and root not in candidate.parents:
            raise ValueError("workspace must be work root or a directory inside it.")
        return candidate
    raise ValueError(f"Unsupported directory field: {field}")


def _safe_abs_or_rel_path(
    work_root: Path, path_str: str, *, create_parent: bool = True
) -> Path:
    """Resolve an absolute or work-root-relative path without escaping the root."""

    raw = (path_str or "").strip()
    if not raw:
        raise ValueError("Path cannot be empty.")
    p = Path(raw)
    target = (p if p.is_absolute() else (work_root / p)).resolve()
    if work_root != target and work_root not in target.parents:
        raise ValueError("Path must stay inside work root.")
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _safe_task_name(value: str) -> str:
    task = re.sub(r"[^0-9a-zA-Z_-]+", "-", value.strip()).strip("-_")
    return task or "cv-workflow"


def _relative_to_work_root(path: Path, work_root: Path) -> str:
    resolved = path.resolve()
    root = work_root.resolve()
    return str(resolved.relative_to(root)) if (resolved == root or root in resolved.parents) else str(resolved)


def _task_artifact_path(task_dir: Path, requested_path: Any, default_path: str) -> tuple[Path, str]:
    """Resolve a portable output path while keeping it in one task workspace."""

    raw = str(requested_path or "").strip() or default_path
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError("Task output paths must be relative to workspace/<task>.")
    root = task_dir.resolve()
    target = (root / candidate).resolve()
    if target == root or root not in target.parents:
        raise ValueError("Task output paths must stay inside workspace/<task>.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target, candidate.as_posix()


def _resolve_task_dir(workspace_root: Path, task_name: str) -> Path:
    """Create and verify one task directory without following an external link."""

    workspace = workspace_root.resolve()
    candidate = workspace / _safe_task_name(task_name)
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except FileExistsError as exc:
        raise ValueError(f"Cannot create task directory: {candidate}") from exc
    task_dir = candidate.resolve()
    if task_dir == workspace or workspace not in task_dir.parents:
        raise ValueError("Task directory must stay inside workspace/<task>.")
    return task_dir


def _graph_bundle(
    graph_payload: dict[str, Any],
    repo_root: Path,
    work_root: Path,
    workspace_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Persist the canonical graph and handoff files under workspace/<task>."""

    graph = normalized_graph(graph_payload)
    settings = graph.setdefault("settings", {})
    workspace_root = _resolve_workspace_root(work_root, str(workspace_root) if workspace_root else None)
    task_dir = _resolve_task_dir(workspace_root, str(settings.get("task_name", "cv-workflow")))
    atoms_path = _safe_abs_or_rel_path(
        work_root, str(settings.get("atoms_path", "")), create_parent=False
    )
    if not atoms_path.exists():
        raise ValueError(f"Structure not found: {atoms_path}")
    cutoff = float(settings.get("cutoff", 6.0))
    max_neighbors = int(settings.get("max_neighbors", 512))
    if cutoff <= 0 or max_neighbors <= 0:
        raise ValueError("cutoff and max_neighbors must be positive.")

    script_path, script_rel = _task_artifact_path(
        task_dir, settings.get("script_path"), "simulation/build_model.py"
    )
    pt_path, pt_rel = _task_artifact_path(
        task_dir, settings.get("pt_path"), "simulation/GASCVModel.pt"
    )
    pt2_path, _ = _task_artifact_path(
        task_dir, settings.get("pt2_path"), Path(pt_rel).with_suffix(".pt2").as_posix()
    )
    manifest_path, _ = _task_artifact_path(
        task_dir,
        settings.get("manifest_path"),
        Path(pt_rel).with_suffix(".manifest.json").as_posix(),
    )
    if pt_path.suffix != ".pt":
        raise ValueError("TorchScript output must end in .pt.")
    if pt2_path != pt_path.with_suffix(".pt2") or manifest_path != pt_path.with_suffix(".manifest.json"):
        raise ValueError(
            "Bundle outputs must share one stem: MODEL.pt, MODEL.pt2, and MODEL.manifest.json."
        )
    gascfg_path, gascfg_rel = _task_artifact_path(
        task_dir, settings.get("gascfg_path"), "simulation/GAScfg.yaml"
    )
    runin_path, runin_rel = _task_artifact_path(
        task_dir, settings.get("run_in_path"), "simulation/run.in.snippet"
    )
    yaml_path, _ = _task_artifact_path(task_dir, "workflow.yaml", "workflow.yaml")
    markdown_path, _ = _task_artifact_path(task_dir, "workflow.md", "workflow.md")

    # Persist portable task-relative targets.  The rendered script receives
    # resolved local paths separately, so collaborators do not inherit a
    # machine-specific absolute output path in the canonical workflow file.
    settings.update(
        {
            "work_root": str(work_root.resolve()),
            "workspace": str(workspace_root),
            "script_path": script_rel,
            "pt_path": pt_rel,
            "gascfg_path": gascfg_rel,
            "run_in_path": runin_rel,
            "workflow_path": _relative_to_work_root(yaml_path, work_root),
        }
    )

    render_graph = normalized_graph(graph)
    render_settings = render_graph.setdefault("settings", {})
    render_settings["atoms_path"] = str(atoms_path)
    render_settings["pt_path"] = str(pt_path)
    catalog = build_catalog(repo_root)
    plan = validate_graph(render_graph, catalog)
    script_path.write_text(render_workflow_script(render_graph, catalog, repo_root), encoding="utf-8")
    save_workflow_yaml(graph, yaml_path)
    markdown_path.write_text(workflow_markdown(graph, catalog), encoding="utf-8")

    cfg_script = repo_root / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "write_gascfg.py"
    deployment_backend = str(settings["deployment_backend"]).lower()
    deployment_path = pt2_path if deployment_backend == "aoti" else pt_path
    model_ref = os.path.relpath(deployment_path, start=gascfg_path.parent).replace("\\", "/")
    cfg_cmd = [
        sys.executable,
        str(cfg_script),
        str(atoms_path),
        str(gascfg_path),
        "--mode",
        plan["mode"] if plan["mode"] in {"cvonly", "opes"} else "bias",
        "--model",
        model_ref,
        "--cv-size",
        str(plan["cv_size"]),
        "--neighbor-rc",
        str(cutoff),
        "--max-neighbors",
        str(max_neighbors),
        "--max-cv-nums",
        str(int(settings.get("max_cv_nums", 2))),
        "--overwrite",
    ]
    if plan["mode"] == "opes":
        cfg_cmd.extend(
            [
                "--opes-max-kernels",
                str(int(settings.get("opes_kernel_capacity", 4096))),
            ]
        )
    cfg_proc = subprocess.run(cfg_cmd, cwd=str(work_root), capture_output=True, text=True, timeout=120)
    if cfg_proc.returncode != 0:
        raise RuntimeError(f"Could not create GAScfg.yaml: {cfg_proc.stderr.strip() or cfg_proc.stdout.strip()}")
    cfg_data = json.loads(cfg_proc.stdout)
    runin_path.write_text(str(cfg_data["run_in"]) + "\n", encoding="utf-8")
    artifacts = {
        "task_dir": _relative_to_work_root(task_dir, work_root),
        "workspace": _relative_to_work_root(workspace_root, work_root),
        "workflow_yaml": _relative_to_work_root(yaml_path, work_root),
        "workflow_markdown": _relative_to_work_root(markdown_path, work_root),
        "script": _relative_to_work_root(script_path, work_root),
        "pt": _relative_to_work_root(pt_path, work_root),
        "pt2": _relative_to_work_root(pt2_path, work_root),
        "manifest": _relative_to_work_root(manifest_path, work_root),
        "deployment_backend": deployment_backend,
        "gascfg": _relative_to_work_root(gascfg_path, work_root),
        "run_in": _relative_to_work_root(runin_path, work_root),
        "structure": _relative_to_work_root(atoms_path, work_root),
    }
    return render_graph, plan, artifacts


class GuiHandler(BaseHTTPRequestHandler):
    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, text: str, status: int = 200) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            if not GRAPH_UI_PATH.exists():
                self._html("<h1>Missing graph UI file</h1>", status=500)
                return
            self._html(GRAPH_UI_PATH.read_text(encoding="utf-8"))
            return
        if path == "/api/catalog":
            try:
                qs = parse_qs(parsed.query or "")
                repo_dir = (qs.get("repo_dir", [""])[0] or "").strip()
                work_dir = (qs.get("work_root", [""])[0] or "").strip()
                repo_root = _resolve_repo_root(repo_dir or None)
                work_root = _resolve_work_root(work_dir or None, repo_root)
                workspace_root = _resolve_workspace_root(work_root, None)
                catalog = build_catalog(repo_root)
                self._json(
                    {
                        "catalog": catalog,
                        "repo_dir": str(repo_root),
                        "work_root": str(work_root),
                        "workspace": str(workspace_root),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, status=400)
            return
        self._json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        if self.path not in {
            "/api/pick-directory",
            "/api/graph/save",
            "/api/graph/build",
            "/api/graph/validate",
            "/api/graph/load",
            "/api/graph/export",
            "/api/graph/import",
        }:
            self._json({"error": "Not found"}, status=404)
            return
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            settings = payload.get("settings", {}) if isinstance(payload, dict) else {}
            if self.path == "/api/graph/export":
                self._json({"ok": True, "yaml": dump_workflow_yaml(payload.get("graph"))})
                return
            if self.path == "/api/graph/import":
                graph = parse_workflow_yaml(payload.get("yaml", ""))
                if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
                    raise ValueError("An editor workflow needs nodes and edges lists.")
                self._json({"ok": True, "graph": graph})
                return
            if self.path == "/api/pick-directory":
                field = str(payload.get("field", "")).strip()
                initial_dir = str(payload.get("initial_dir", "")).strip()
                title = str(payload.get("title", "")).strip()
                selected = _pick_directory(initial_dir, title)
                if selected is None:
                    self._json({"ok": True, "cancelled": True})
                    return
                resolved = _validate_picked_directory(
                    field,
                    selected,
                    repo_dir=str(payload.get("repo_dir", "")).strip() or None,
                    work_root=str(payload.get("work_root", "")).strip() or None,
                )
                self._json({"ok": True, "path": str(resolved)})
                return
            if self.path == "/api/graph/load":
                if not isinstance(settings, dict):
                    raise ValueError("settings must be an object.")
                repo_root = _resolve_repo_root(str(settings.get("repo_dir", "")).strip() or None)
                work_root = _resolve_work_root(
                    str(settings.get("work_root", "")).strip() or None, repo_root
                )
                workspace_root = _resolve_workspace_root(
                    work_root, str(settings.get("workspace", "")).strip() or None
                )
                path = str(payload.get("path", settings.get("workflow_path", ""))).strip()
                source = _safe_abs_or_rel_path(work_root, path, create_parent=False)
                if not source.exists():
                    raise ValueError(f"Workflow YAML not found: {source}")
                graph = load_workflow_yaml(source)
                graph_settings = graph.setdefault("settings", {})
                # The roots selected in the current editor are authoritative;
                # an imported YAML may carry paths from another machine.
                graph_settings["repo_dir"] = str(repo_root)
                graph_settings["work_root"] = str(work_root)
                graph_settings["workspace"] = str(workspace_root)
                self._json({"ok": True, "graph": graph, "path": _relative_to_work_root(source, work_root)})
                return
            graph_payload = payload.get("graph", {}) if isinstance(payload, dict) else {}
            if not isinstance(graph_payload, dict):
                raise ValueError("graph must be an object.")
            graph_settings = graph_payload.get("settings", {})
            if not isinstance(graph_settings, dict):
                raise ValueError("graph.settings must be an object.")
            repo_root = _resolve_repo_root(str(graph_settings.get("repo_dir", "")).strip() or None)
            work_root = _resolve_work_root(
                str(graph_settings.get("work_root", "")).strip() or None, repo_root
            )
            workspace_root = _resolve_workspace_root(
                work_root, str(graph_settings.get("workspace", "")).strip() or None
            )
            graph, plan, artifacts = _graph_bundle(graph_payload, repo_root, work_root, workspace_root)
            if self.path == "/api/graph/save":
                self._json(
                    {
                        "ok": True,
                        "mode": plan["mode"],
                        "cv_size": plan["cv_size"],
                        "artifacts": artifacts,
                        "work_root": str(work_root),
                        "workspace": str(workspace_root),
                        "script": (work_root / artifacts["script"]).read_text(encoding="utf-8"),
                    }
                )
                return
            script_path = work_root / artifacts["script"]
            pt_path = work_root / artifacts["pt"]
            pt2_path = work_root / artifacts["pt2"]
            deployment_path = (
                pt2_path if artifacts["deployment_backend"] == "aoti" else pt_path
            )
            if self.path == "/api/graph/build":
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=str(work_root),
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                self._json(
                    {
                        "ok": proc.returncode == 0 and deployment_path.exists(),
                        "returncode": proc.returncode,
                        "stdout": proc.stdout[-12000:],
                        "stderr": proc.stderr[-12000:],
                        "pt_exists": pt_path.exists(),
                        "pt2_exists": pt2_path.exists(),
                        "artifacts": artifacts,
                        "work_root": str(work_root),
                        "workspace": str(workspace_root),
                    },
                    status=200 if proc.returncode == 0 and deployment_path.exists() else 400,
                )
                return
            if not deployment_path.exists():
                raise ValueError(
                    f"No {deployment_path.suffix} deployment artifact found. "
                    "Build the workflow before contract validation."
                )
            validator = repo_root / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "validate_model.py"
            validate_cmd = [
                sys.executable,
                str(validator),
                str(deployment_path),
                str(
                    _safe_abs_or_rel_path(
                        work_root, str(graph["settings"]["atoms_path"]), create_parent=False
                    )
                ),
                "--mode",
                plan["mode"] if plan["mode"] in {"cvonly", "opes"} else "bias",
                "--cutoff",
                str(graph["settings"].get("cutoff", 6.0)),
                "--cv-size",
                str(plan["cv_size"]),
                "--history-size",
                str(min(2, int(graph["settings"].get("max_cv_nums", 2)))),
            ]
            if plan["mode"] == "opes":
                validate_cmd.extend(
                    [
                        "--kernel-capacity",
                        str(int(graph["settings"].get("opes_kernel_capacity", 4096))),
                    ]
                )
            proc = subprocess.run(validate_cmd, cwd=str(work_root), capture_output=True, text=True, timeout=300)
            try:
                validation = json.loads(proc.stdout) if proc.stdout.strip() else None
            except json.JSONDecodeError:
                validation = None
            self._json(
                {
                    "ok": proc.returncode == 0 and bool(validation and validation.get("ok")),
                    "returncode": proc.returncode,
                    "validation": validation,
                    "stdout": proc.stdout[-12000:],
                    "stderr": proc.stderr[-12000:],
                    "artifacts": artifacts,
                    "work_root": str(work_root),
                    "workspace": str(workspace_root),
                },
                status=200 if proc.returncode == 0 else 400,
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "error": str(exc)}, status=400)


def serve(host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), GuiHandler)
    print(f"CV/Bias GUI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
