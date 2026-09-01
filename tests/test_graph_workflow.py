from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from ase import Atoms
from ase.io import write

from base.colvar import CoordNum
from base.combine import CVOnlyProcedure
from base.neighbor import PCVectorLB
from base.switch import LessThanCubic
from tools.cv_bias_gui_server import (
    DEFAULT_WORK_ROOT,
    _graph_bundle,
    _load_simple_yaml,
    _safe_abs_or_rel_path,
    _validate_picked_directory,
    _resolve_work_root,
    _resolve_workspace_root,
    build_catalog,
)
from tools.graph_workflow import render_workflow_script, validate_graph, workflow_markdown


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "agents" / "skills" / "pygas-check-gpumd-contract" / "scripts" / "validate_model.py"


class DirectCoordNum(CVOnlyProcedure):
    """The hand-written reference for the default visual CVOnly graph."""

    def __init__(self) -> None:
        super().__init__({"Settings": {"cv_internal_dtype": None}})
        self.neighbor = PCVectorLB()
        self.cv = CoordNum(2, LessThanCubic(0.8, 1.4))
        self.cv_dim = 1

    def _cal_cv(self, pos, cell, side_array):
        pcvector = self.neighbor.forward(pos, cell, side_array)
        value = self.cv.forward(pcvector, side_array)
        return value.reshape(-1).mean().unsqueeze(0)


def structure() -> Atoms:
    return Atoms(
        "H2",
        positions=[[4.5, 5.0, 5.0], [5.5, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )


def graph(mode: str, xyz: Path, pt: Path, neighbor_name: str = "PCVectorLB") -> dict:
    nodes = [
        {"id": "input", "kind": "input", "title": "Inputs", "position": {"x": 0, "y": 0}},
        {
            "id": "neighbor",
            "kind": "neighbor",
            "title": "Neighbor",
            "alias": "neighbor",
            "class_name": neighbor_name,
            "params": (
                {"internal_dtype": "None"}
                if neighbor_name == "PCVectorLB"
                else {"bonds": "torch.tensor([[1, 1]], dtype=torch.long)", "internal_dtype": "None"}
            ),
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "switch",
            "kind": "switch",
            "title": "Switch",
            "alias": "switch",
            "class_name": "LessThanCubic",
            "params": {"d0": "0.8", "dmax": "1.4"},
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "cv",
            "kind": "cv",
            "title": "CN",
            "alias": "coordnum",
            "class_name": "CoordNum",
            "params": {"internal_dtype": "None"},
            "position": {"x": 0, "y": 0},
        },
        {
            "id": "reduce",
            "kind": "reduce",
            "title": "Mean",
            "alias": "mean_cv",
            "params": {"operation": "mean"},
            "position": {"x": 0, "y": 0},
        },
        {"id": "collect", "kind": "collect", "title": "Collect CV", "position": {"x": 0, "y": 0}},
        {"id": "output", "kind": "output", "title": "Outputs", "position": {"x": 0, "y": 0}},
    ]
    edges = [
        ("input", "pos", "neighbor", "pos"),
        ("input", "cell", "neighbor", "cell"),
        ("input", "side_array", "neighbor", "side_array"),
        ("neighbor", "pcvector", "cv", "pcvector"),
        ("neighbor", "side_array", "cv", "side_array"),
        ("switch", "switch", "cv", "switch_func"),
        ("cv", "value", "reduce", "value"),
        ("reduce", "value", "collect", "value"),
        ("collect", "cv", "output", "cv"),
    ]
    if mode == "metad":
        nodes.insert(
            -1,
            {
                "id": "bias",
                "kind": "bias",
                "title": "MetaD",
                "alias": "bias",
                "class_name": "MetaDGaussianBias",
                "params": {
                    "sigma": "torch.tensor([0.1])",
                    "weight": "torch.tensor([0.01])",
                    "scale": "torch.tensor([1.0])",
                    "clamp_factor": "5",
                },
                "position": {"x": 0, "y": 0},
            },
        )
        edges.extend(
            [
                ("collect", "cv", "bias", "cv"),
                ("input", "cv_traj", "bias", "cv_traj"),
                ("input", "bias_traj", "bias", "bias_traj"),
                ("bias", "bias", "output", "bias"),
            ]
        )
    return {
        "version": 1,
        "mode": mode,
        "settings": {
            "class_name": f"Graph{mode}",
            "atoms_path": str(xyz),
            "pt_path": str(pt),
            "dtype_expr": "torch.double",
            "device_expr": "torch.device('cpu')",
            "cv_internal_dtype_expr": "None",
            "cutoff": 2.5,
            "opes": {
                "mode": "METAD",
                "temperature": 300.0,
                "barrier": 0.2,
                "bias_factor": 8.0,
                "pace": 1,
                "sigma": [0.1],
                "fixed_sigma": True,
                "compression_threshold": 1.0,
                "periodic_min": [0.0],
                "periodic_max": [0.0],
            },
        },
        "nodes": nodes,
        "edges": [
            {"id": f"e{i}", "source": {"node": a, "port": b}, "target": {"node": c, "port": d}}
            for i, (a, b, c, d) in enumerate(edges)
        ],
    }


def run_script(script: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def test_visual_graph_cvonly_matches_direct_code_and_contract(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-cvonly.pt"
    script = tmp_path / "build_graph.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("cvonly", xyz, pt)
    plan = validate_graph(payload, catalog)
    assert plan["cv_size"] == 1
    assert "configuration" in workflow_markdown(payload, catalog)
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    assert pt.exists()

    inputs = {
        "positions": torch.tensor(structure().positions, dtype=torch.double),
        "cell": torch.tensor(structure().cell.array, dtype=torch.double),
        "side_array": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
    }
    direct = torch.jit.script(DirectCoordNum().to(dtype=torch.double).eval())(inputs)
    built = torch.jit.load(str(pt))(inputs)
    assert torch.allclose(built["cv_now"], direct["cv_now"])
    assert torch.count_nonzero(built["bias"]).item() == 0

    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "cvonly", "--cutoff", "2.5", "--cv-size", "1"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["ok"] is True


def test_visual_graph_metad_builds_and_validates(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-metad.pt"
    script = tmp_path / "build_metad.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("metad", xyz, pt)
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "bias", "--cutoff", "2.5", "--cv-size", "1", "--history-size", "2"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["mode"] == "bias"


def test_visual_graph_opes_builds_independent_state_abi(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "graph-opes.pt"
    script = tmp_path / "build_opes.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("opes", xyz, pt)
    plan = validate_graph(payload, catalog)
    assert plan["mode"] == "opes"
    rendered = render_workflow_script(payload, catalog, ROOT)
    assert "class Graphopes(OPESProcedure)" in rendered
    assert "cv_traj" not in rendered.split("class Graphopes", 1)[1]
    script.write_text(rendered, encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(pt),
            str(xyz),
            "--mode",
            "opes",
            "--cutoff",
            "2.5",
            "--cv-size",
            "1",
            "--kernel-capacity",
            "32",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(validated.stdout)
    assert result["mode"] == "opes"
    assert result["outputs"]["opes_state_scalars"]["shape"] == [14]


def test_opes_graph_rejects_implicit_dimension_choices(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("opes", xyz, tmp_path / "bad.pt")
    payload["settings"]["opes"]["sigma"] = [0.1, 0.2]
    with pytest.raises(ValueError, match="sigma list"):
        validate_graph(payload, build_catalog(ROOT))


def test_visual_graph_types_filter_preserves_filtered_side_array(tmp_path: Path) -> None:
    xyz = tmp_path / "h2.extxyz"
    pt = tmp_path / "filter-cvonly.pt"
    script = tmp_path / "build_filter.py"
    write(xyz, structure(), format="extxyz")
    catalog = build_catalog(ROOT)
    payload = graph("cvonly", xyz, pt, neighbor_name="PCVectorTypesFilter")
    script.write_text(render_workflow_script(payload, catalog, ROOT), encoding="utf-8")
    run_script(script)
    validated = subprocess.run(
        [sys.executable, str(VALIDATOR), str(pt), str(xyz), "--mode", "cvonly", "--cutoff", "2.5", "--cv-size", "1"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(validated.stdout)["n_edges"] == 2


def test_graph_bundle_writes_portable_yaml_markdown_and_handoff_files(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {
            "task_name": "portable-graph",
            "atoms_path": "structure.extxyz",
            "script_path": "build/custom_builder.py",
            "pt_path": "models/custom-output.pt",
            "gascfg_path": "config/custom-GAScfg.yaml",
            "run_in_path": "config/custom-run.in",
        }
    )
    workspace_root = _resolve_workspace_root(work_root, "calculation-workspace")
    rendered, plan, artifacts = _graph_bundle(payload, ROOT, work_root, workspace_root)
    task_dir = work_root / artifacts["task_dir"]
    workflow_yaml = task_dir / "workflow.yaml"
    workflow_markdown_path = task_dir / "workflow.md"
    assert plan["mode"] == "cvonly"
    assert (work_root / artifacts["script"]).exists()
    assert (work_root / artifacts["gascfg"]).exists()
    assert (work_root / artifacts["run_in"]).read_text(encoding="utf-8").startswith(
        "GASMD ../models/custom-output.pt custom-GAScfg.yaml"
    )
    yaml_text = workflow_yaml.read_text(encoding="utf-8")
    assert "script_path: \"build/custom_builder.py\"" in yaml_text
    assert "pt_path: \"models/custom-output.pt\"" in yaml_text
    assert "# pyGAS workflow" in workflow_markdown_path.read_text(encoding="utf-8")
    assert rendered["settings"]["pt_path"].endswith("models\\custom-output.pt")
    assert rendered["settings"]["workspace"] == str(workspace_root)
    loaded = _load_simple_yaml(yaml_text)
    loaded["settings"]["cutoff"] = 4.5  # representative human YAML adjustment
    assert validate_graph(loaded, build_catalog(ROOT))["cv_size"] == 1
    assert _load_simple_yaml("node:\n  params:\n    {}\n") == {"node": {"params": {}}}


def test_workspace_defaults_to_work_root_and_stays_below_it(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    assert DEFAULT_WORK_ROOT == ROOT / "workspace"
    assert _resolve_workspace_root(work_root, None) == work_root
    assert _resolve_workspace_root(work_root, "task-data") == work_root / "task-data"
    try:
        _resolve_workspace_root(work_root, str(tmp_path / "elsewhere"))
    except ValueError as exc:
        assert "inside it" in str(exc)
    else:
        raise AssertionError("Expected a workspace outside work root to be rejected.")


def test_work_root_defaults_to_the_selected_repo_workspace(tmp_path: Path) -> None:
    alternate_repo = tmp_path / "alternate-repo"
    alternate_repo.mkdir()
    assert _resolve_work_root(None, alternate_repo) == alternate_repo / "workspace"


def test_read_path_resolution_does_not_create_missing_parent_directories(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    missing = _safe_abs_or_rel_path(work_root, "missing/workflow.yaml", create_parent=False)
    assert missing == work_root / "missing" / "workflow.yaml"
    assert not (work_root / "missing").exists()


def test_graph_bundle_rejects_task_output_outside_its_workspace(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {"task_name": "bounded-output", "atoms_path": "structure.extxyz", "pt_path": "../outside.pt"}
    )
    try:
        _graph_bundle(payload, ROOT, work_root)
    except ValueError as exc:
        assert "workspace/<task>" in str(exc)
    else:
        raise AssertionError("Expected an output path outside the task workspace to be rejected.")


def test_graph_bundle_rejects_a_task_symlink_outside_workspace(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    work_root.mkdir()
    xyz = work_root / "structure.extxyz"
    write(xyz, structure(), format="extxyz")
    workspace_root = _resolve_workspace_root(work_root, "calculation-workspace")
    outside = tmp_path / "outside"
    outside.mkdir()
    task_link = workspace_root / "linked-task"
    try:
        task_link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if not sys.platform.startswith("win"):
            pytest.skip("Creating directory symlinks is not permitted on this platform.")
        junction = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(task_link), str(outside)],
            capture_output=True,
            text=True,
        )
        if junction.returncode != 0:
            pytest.skip("Creating directory symlinks or junctions is not permitted.")

    payload = graph("cvonly", xyz, work_root / "ignored.pt")
    payload["settings"].update(
        {"task_name": "linked-task", "atoms_path": "structure.extxyz"}
    )
    with pytest.raises(ValueError, match="workspace/<task>"):
        _graph_bundle(payload, ROOT, work_root, workspace_root)
    assert not (outside / "workflow.yaml").exists()


def test_graph_editor_flow_controls_are_wired_and_recover_fixed_nodes() -> None:
    graph_html = (ROOT / "tools" / "cv_bias_gui" / "graph.html").read_text(encoding="utf-8")
    for kind in ("input", "reduce", "collect", "output"):
        assert f'data-add="{kind}"' in graph_html
    assert "document.querySelectorAll('[data-add]').forEach" in graph_html
    assert "const fixed=['input','output'].includes(kind);" in graph_html
    assert "node.id=kind" in graph_html


def test_picked_directories_follow_repo_and_workspace_boundaries(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    (repo_root / "base").mkdir(parents=True)
    work_root = repo_root / "work"
    work_root.mkdir()
    workspace = work_root / "task-data"
    workspace.mkdir()

    assert _validate_picked_directory("repo_dir", repo_root) == repo_root
    assert _validate_picked_directory("work_root", work_root, repo_dir=str(repo_root)) == work_root
    assert (
        _validate_picked_directory(
            "workspace", workspace, repo_dir=str(repo_root), work_root=str(work_root)
        )
        == workspace
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="workspace must be work root"):
        _validate_picked_directory(
            "workspace", outside, repo_dir=str(repo_root), work_root=str(work_root)
        )


def test_graph_editor_exposes_directory_browse_controls_and_window_panning() -> None:
    graph_html = (ROOT / "tools" / "cv_bias_gui" / "graph.html").read_text(encoding="utf-8")
    for field in ("repo_dir", "work_root", "workspace"):
        assert f'data-browse="{field}"' in graph_html
    assert "'/api/pick-directory'" in graph_html
    assert "workspace.addEventListener('pointermove',move)" in graph_html
    assert "workspace.setPointerCapture?.(pointerId)" in graph_html
    assert "function updateCanvasSize()" in graph_html
    assert "touch-action:none" in graph_html
