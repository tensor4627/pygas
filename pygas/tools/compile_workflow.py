"""Compile a saved CV graph on the current host; scheduling and MD are separate."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive(config: dict, key: str, *, integer: bool = True) -> int | float:
    if key not in config:
        raise ValueError(f"GAScfg.yaml is missing compilation field {key!r}")
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"GAScfg.{key} must be a positive {'integer' if integer else 'number'}")
    if not math.isfinite(float(value)) or value <= 0 or (integer and int(value) != value):
        raise ValueError(f"GAScfg.{key} must be a positive {'integer' if integer else 'number'}")
    return int(value) if integer else float(value)


def _bind(settings: dict, key: str, value: int | float) -> None:
    if key in settings and settings[key] is not None:
        raw = settings[key]
        if isinstance(raw, bool):
            raise ValueError(f"workflow.settings.{key} conflicts with GAScfg.yaml")
        try:
            equal = math.isclose(float(raw), float(value), rel_tol=0., abs_tol=1e-12)
        except (ValueError, TypeError):
            equal = False
        if not equal:
            raise ValueError(f"workflow.settings.{key}={raw!r} conflicts with GAScfg.yaml value {value}")
    settings[key] = value


def preflight_aoti(device: str) -> dict[str, Any]:
    """Check this node's compiler environment, without submitting or starting MD."""
    import torch

    if platform.system() != 'Linux':
        raise RuntimeError('AOTI --pt2 compilation requires Linux/WSL on the allocated GPU node')
    if torch.__version__.split('+')[0] != '2.13.0':
        raise RuntimeError(f'AOTI --pt2 compilation requires PyTorch 2.13.0, got {torch.__version__}')
    target = torch.device(device)
    if target.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('AOTI --pt2 compilation requires an available CUDA device; no .pt fallback')
    cuda_root = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    nvcc = str(Path(cuda_root) / 'bin' / 'nvcc') if cuda_root else shutil.which('nvcc')
    if not nvcc or not Path(nvcc).is_file():
        raise RuntimeError('AOTI --pt2 compilation needs the matching CUDA toolkit (nvcc / CUDA_HOME)')
    result = subprocess.run([nvcc, '--version'], capture_output=True, text=True, check=True)
    import re
    match = re.search(r'release\s+(\d+\.\d+)', result.stdout + result.stderr)
    if not match or match.group(1) != torch.version.cuda:
        raise RuntimeError(f'CUDA toolkit does not match PyTorch CUDA {torch.version.cuda}: {result.stdout.strip()}')
    return {'torch': torch.__version__, 'cuda': torch.version.cuda, 'nvcc': nvcc,
            'device': str(target), 'compute_capability': list(torch.cuda.get_device_capability(target)),
            'cxx11_abi': bool(torch.compiled_with_cxx11_abi())}


@contextmanager
def _in_directory(directory: Path):
    previous = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)


def _sources(workflow: Path, model: Path, config: Path, graph: dict) -> dict:
    paths = {'workflow': workflow, 'structure': model, 'gascfg': config}
    package_root = Path(__file__).resolve().parents[1]
    paths.update({f'pygas_base_{path.stem}': path for path in sorted((package_root / 'base').glob('*.py'))})
    paths.update(pygas_compiler=Path(__file__).resolve(), pygas_renderer=package_root / 'tools/graph_workflow.py',
                 pygas_catalog=package_root / 'tools/catalog.py')
    dependencies = graph.get('settings', {}).get('dependencies', [])
    if not isinstance(dependencies, list) or any(not isinstance(x, str) for x in dependencies):
        raise ValueError('settings.dependencies must be a list of file paths relative to the YAML directory')
    for index, filename in enumerate(dependencies):
        paths[f'dependency_{index}'] = (workflow.parent / filename).resolve()
    nodes = graph.get('nodes', [])
    if not isinstance(nodes, list) or any(not isinstance(node, dict) for node in nodes):
        raise ValueError('workflow.nodes must be a list of node objects')
    for index, node in enumerate(nodes):
        if node.get('class_name') == 'EnvSim':
            params = node.setdefault('params', {})
            # EnvSim must derive its ordered types and N from the selected model.
            params['atoms_path'] = repr(str(model))
            expression = params.get('ref_path', "'EnvSimReferences.xyz'")
            try:
                filename = ast.literal_eval(str(expression))
            except (ValueError, SyntaxError):
                if not dependencies:
                    raise ValueError('Dynamic EnvSim.ref_path requires the reference file in settings.dependencies')
                continue  # The user must declare all files used by the expression.
            if isinstance(filename, str):
                path = (workflow.parent / filename).resolve()
                paths[f'envsim_reference_{index}'] = path
                params['ref_path'] = repr(str(path))
    result = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'{name} input not found: {path}')
        result[name] = {'path': str(path), 'sha256': _sha256(path)}
    return result


def _assert_sources(sources: dict) -> None:
    for name, entry in sources.items():
        path = Path(entry['path'])
        if not path.is_file() or _sha256(path) != entry['sha256']:
            raise RuntimeError(f'{name} input changed; regenerate the build source with pygas compile: {path}')


def _output_paths(outputs: dict[str, str]) -> dict[str, Path]:
    primary = Path(outputs.get('aoti') or outputs['torchscript'])
    result = {key: Path(value) for key, value in outputs.items()}
    result['source'] = primary.with_suffix('.build.py')
    result['report'] = primary.with_suffix('.compile.json')
    for number, path in enumerate(dict.fromkeys(Path(x).with_suffix('.manifest.json') for x in outputs.values())):
        result[f'manifest_{number}'] = path
    if len(set(result.values())) != len(result):
        raise ValueError('Compilation output paths collide')
    return result


def _check_outputs(paths: dict[str, Path], sources: dict, overwrite: bool) -> None:
    input_paths = {Path(x['path']) for x in sources.values()}
    for path in paths.values():
        if path in input_paths:
            raise ValueError(f'Compilation output would overwrite an input: {path}')
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(f'Refusing to overwrite {path}; use --overwrite for existing output files')


def _publish(files: dict[Path, Path], *, overwrite: bool) -> None:
    """Publish already validated files, restoring existing files on a write failure."""
    temporary = {}
    backups = {}
    installed = []
    try:
        for source, target in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not overwrite:
                raise FileExistsError(f'Refusing to overwrite {target}')
            with tempfile.NamedTemporaryFile(prefix='.pygas-compile-', dir=target.parent, delete=False) as handle:
                pending = Path(handle.name)
            temporary[target] = pending
            shutil.copy2(source, pending)
            if target.exists():
                with tempfile.NamedTemporaryFile(prefix='.pygas-backup-', dir=target.parent, delete=False) as handle:
                    backup = Path(handle.name)
                backups[target] = backup
                shutil.copy2(target, backup)
        for target, pending in temporary.items():
            os.replace(pending, target)
            installed.append(target)
    except BaseException:
        for target in reversed(installed):
            if target in backups:
                os.replace(backups.pop(target), target)
            else:
                target.unlink(missing_ok=True)
        raise
    finally:
        for path in (*temporary.values(), *backups.values()):
            path.unlink(missing_ok=True)


def _examples(model, atoms, request: dict) -> dict:
    import numpy as np
    import torch
    from ase.neighborlist import neighbor_list
    cfg = request['config']
    device = next(model.buffers()).device
    i, j = neighbor_list('ij', atoms, cfg['neighbor_rc'], self_interaction=False)
    if len(i) and int(np.bincount(i, minlength=len(atoms)).max()) > cfg['max_neighbors']:
        raise ValueError('Representative structure exceeds GAScfg.max_neighbors; increase the declared capacity')
    inputs = {'positions': torch.as_tensor(atoms.positions, device=device, dtype=torch.double),
              'cell': torch.as_tensor(atoms.cell.array, device=device, dtype=torch.double),
              'side_array': torch.as_tensor(np.column_stack((i,j)), device=device, dtype=torch.int64).reshape(-1,2)}
    if request['route'] == 'opes':
        inputs.update(model.initialize_state(cfg['opes_max_kernels']))
        inputs['opes_step'] = torch.tensor(0, device=device, dtype=torch.int64)
    else:
        inputs.update(cv_traj=torch.zeros((cfg['max_cv_nums'], cfg['cv_size']), device=device, dtype=torch.double),
                      bias_traj=torch.zeros(cfg['max_cv_nums'], device=device, dtype=torch.double),
                      saved_cv_nums=torch.zeros((), device=device, dtype=torch.int32))
    return inputs


def _selfcheck(model, inputs: dict, paths: dict, route: str) -> dict:
    import torch
    from pygas.base.artifact import ArtifactRunner, route_names
    names = route_names(route)[1]
    expected = copy.deepcopy(model)(dict(inputs))
    results = {}
    for kind, path in paths.items():
        runner = ArtifactRunner(path, inputs['positions'].device)
        actual = runner(dict(inputs))
        for name in names:
            a, b = actual[name], expected[name]
            if a.is_floating_point():
                if not bool(torch.isfinite(a).all()):
                    raise RuntimeError(f'{kind} export has nonfinite output {name}')
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
            elif not torch.equal(a,b):
                raise RuntimeError(f'{kind} export changed {name}')
        cv_size, n_atoms = inputs['cv_traj'].shape[1] if 'cv_traj' in inputs else inputs['opes_sigma0'].numel(), len(inputs['positions'])
        if actual['cv_now'].shape != (cv_size,) or actual['forces'].shape != (n_atoms,3) or actual['virial'].shape != (9,) or actual['bias'].numel() != 1:
            raise RuntimeError(f'{kind} export violates the fixed GPU-Sampling output schema')
        results[kind] = {'saved_reload_selfcheck': 'passed'}
    return results


def export_compiled_model(model, atoms, request: dict, build_source: Path, *, overwrite: bool = False) -> dict:
    """Compile and publish one model; no config generation, scheduler, or MD."""
    from pygas.base.artifact import export_model_bundle
    _assert_sources(request['sources'])
    destinations = _output_paths(request['outputs'])
    _check_outputs(destinations, request['sources'], overwrite)
    examples = _examples(model, atoms, request)
    if 'aoti' in request['outputs']:
        if examples['side_array'].shape[0] < 2:
            raise ValueError('AOTI compilation requires at least two representative directed edges')
        preflight_aoti(str(examples['positions'].device))
    with tempfile.TemporaryDirectory(prefix='pygas-compile-') as directory:
        stage = Path(directory)
        bundle = export_model_bundle(model, examples, stage/'model', route=request['route'],
            formats=tuple(request['outputs']), deployment_backend='aoti' if 'aoti' in request['outputs'] else 'torchscript',
            neighbor_rc=request['config']['neighbor_rc'], max_neighbors=request['config']['max_neighbors'],
            scientific_metadata=request['scientific_metadata'], build_source=build_source,
            workflow=request['sources']['workflow']['path'], structure=request['sources']['structure']['path'])
        artifacts = {kind: Path(getattr(bundle, kind)) for kind in request['outputs']}
        checks = _selfcheck(model, examples, artifacts, request['route'])
        manifest = json.loads(bundle.manifest.read_text(encoding='utf-8'))
        manifest['sources']['build_source']['path'] = str(destinations['source'])
        manifest['sources']['gascfg'] = request['sources']['gascfg']
        manifest['sources']['dependencies'] = {k:v for k,v in request['sources'].items() if k not in ('workflow','structure','gascfg')}
        publication = {artifacts[k]: destinations[k] for k in request['outputs']}
        source_copy = stage/'snapshot.build.py'
        shutil.copy2(build_source, source_copy)
        publication[source_copy] = destinations['source']
        manifests = []
        for key, target in destinations.items():
            if not key.startswith('manifest_'):
                continue
            payload = copy.deepcopy(manifest)
            for kind, artifact in request['outputs'].items():
                payload['artifacts'][kind]['path'] = os.path.relpath(artifact, target.parent).replace(os.sep,'/')
            path = stage/f'{key}.json'
            path.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            publication[path] = target
            manifests.append(str(target))
        report = {'ok':True, 'operation':'compile', 'route':request['route'], 'config':request['config'],
            'workflow':request['sources']['workflow']['path'], 'structure':request['sources']['structure']['path'],
            'gascfg':request['sources']['gascfg']['path'], 'outputs':request['outputs'],
            'build_source':str(destinations['source']), 'manifests':manifests, 'report':str(destinations['report']),
            'sources':request['sources'], 'selfchecks':checks, 'toolchain':manifest['toolchain'],
            'input_atomic_numbers':atoms.numbers.tolist(), 'input_pbc':atoms.pbc.tolist(),
            'compile_bindings':request['bindings']}
        report_path=stage/'compile.json'
        report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        publication[report_path] = destinations['report']
        _assert_sources(request['sources'])
        _check_outputs(destinations, request['sources'], overwrite)
        _publish(publication, overwrite=overwrite)
        return report


def compile_workflow(workflow: str | Path, model: str | Path = 'model.xyz', config: str | Path = 'GAScfg.yaml', *,
                     pt: str | Path | None = None, pt2: str | Path | None = None,
                     device: str | None = None, overwrite: bool = False) -> dict:
    """Compile explicit artifacts from a graph YAML and read-only structure/config."""
    import yaml
    import torch
    from ase.io import read
    from pygas.tools.graph_workflow import _workflow_class_name, load_workflow_yaml, render_workflow_script
    from pygas.tools.catalog import build_catalog
    workflow, model, config = Path(workflow).resolve(), Path(model).resolve(), Path(config).resolve()
    try:
        graph = load_workflow_yaml(workflow)
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid workflow YAML: {exc}') from exc
    original_version = graph['version']
    original_device_expr = graph.get('settings', {}).get('device_expr')
    settings = graph.setdefault('settings', {})
    sources = _sources(workflow,model,config,graph)
    try:
        with config.open(encoding='utf-8-sig') as handle:
            raw_cfg = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid GAScfg YAML: {exc}') from exc
    if not isinstance(raw_cfg, dict):
        raise ValueError('GAScfg.yaml must contain a mapping')
    cfg = {key:_positive(raw_cfg,key,integer=key!='neighbor_rc') for key in
           ('n_atoms','cv_size','neighbor_rc','max_neighbors','max_cv_nums')}
    atoms = read(model)
    if len(atoms) != cfg['n_atoms']:
        raise ValueError(f"GAScfg.n_atoms={cfg['n_atoms']} does not match model.xyz atom count {len(atoms)}")
    if not math.isfinite(float(atoms.cell.volume)) or abs(float(atoms.cell.volume)) < 1e-12:
        raise ValueError('model.xyz needs a nonsingular simulation cell')
    if original_version >= 2 and 'max_cv_nums' not in settings and 'history_size' in settings:
        _bind(settings, 'history_size', cfg['max_cv_nums'])
    for key, value in (('cutoff',cfg['neighbor_rc']),('max_neighbors',cfg['max_neighbors']),('max_cv_nums',cfg['max_cv_nums'])):
        _bind(settings,key,value)
    if not isinstance(settings.get('dtype_expr','torch.double'), str) or settings.get('dtype_expr','torch.double').strip() not in ('torch.double','torch.float64'):
        raise ValueError('GPU-Sampling external dtype must be torch.double/torch.float64; use cv_internal_dtype_expr for internal precision')
    outputs = {}
    for kind, filename, suffix in (('torchscript',pt,'.pt'),('aoti',pt2,'.pt2')):
        if filename is not None:
            path=Path(filename).resolve()
            if path.suffix != suffix:
                raise ValueError(f'--{suffix[1:]} output must end in {suffix}: {path}')
            outputs[kind]=str(path)
    if not outputs:
        outputs['torchscript']=str(Path('GASCVModel.pt').resolve())
    if graph['mode']=='opes':
        cfg['opes_max_kernels']=_positive(raw_cfg,'opes_max_kernels')
        _bind(settings,'opes_kernel_capacity',cfg['opes_max_kernels'])
    if 'aoti' in outputs and graph['mode'] in ('metad', 'cvonly') and cfg['max_cv_nums'] < 2:
        raise ValueError('AOTI history capacity GAScfg.max_cv_nums must be at least two')
    if device is not None or 'aoti' in outputs:
        settings['device_expr']=f'torch.device({device or "cuda"!r})'
    settings.update(atoms_path=str(model),pt_path=outputs.get('torchscript') or str(Path(outputs['aoti']).with_suffix('.pt')),
                    workflow_path=str(workflow), artifact_formats=list(outputs),
                    deployment_backend='aoti' if 'aoti' in outputs else 'torchscript')
    graph['version']=2
    repo=Path(__file__).resolve().parents[2]
    catalog=build_catalog(repo)
    from pygas.tools.graph_workflow import validate_graph
    plan=validate_graph(graph,catalog)
    if plan['cv_size'] != cfg['cv_size']:
        raise ValueError(f"GAScfg.cv_size={cfg['cv_size']} does not match workflow CV dimension {plan['cv_size']}")
    paths=_output_paths(outputs)
    _check_outputs(paths,sources,overwrite)
    if 'aoti' in outputs:
        preflight_aoti(device or 'cuda')
    request={'route':'bias' if graph['mode']=='metad' else graph['mode'],'config':cfg,'outputs':outputs,
             'sources':sources,'scientific_metadata':settings.get('scientific_metadata',{}),
             'bindings':{'original_workflow_version':original_version,'original_device_expr':original_device_expr,
                         'device_expr':settings.get('device_expr'),
                         'envsim_structure':str(model),'capacity_source':str(config)}}
    source=render_workflow_script(graph,catalog,repo).split('\nif __name__ == "__main__":',1)[0]
    class_name=_workflow_class_name(settings,catalog)
    source += '\nif __name__ == "__main__":\n    import argparse, json\n    from pygas.tools.compile_workflow import export_compiled_model, _in_directory\n    parser = argparse.ArgumentParser(description="Rebuild this frozen CV definition")\n    parser.add_argument("--overwrite", action="store_true")\n    args = parser.parse_args()\n'
    source += f'    request = json.loads({json.dumps(request,ensure_ascii=False)!r})\n'
    source += '    with _in_directory(Path(request["sources"]["workflow"]["path"]).parent):\n'
    source += f'        model = {class_name}(atoms).to(device=device, dtype=dtype).eval()\n'
    source += '        result = export_compiled_model(model, atoms, request, Path(__file__), overwrite=args.overwrite)\n    print(json.dumps(result, indent=2))\n'
    with tempfile.TemporaryDirectory(prefix='pygas-compile-source-') as directory:
        build=Path(directory)/'build.py'
        build.write_text(source,encoding='utf-8')
        module_name='_pygas_compile_'+hashlib.sha256(source.encode()).hexdigest()[:16]
        spec=importlib.util.spec_from_file_location(module_name,build)
        module=importlib.util.module_from_spec(spec)
        sys.modules[module_name]=module
        try:
            with _in_directory(workflow.parent):
                spec.loader.exec_module(module)
                compiled_model=getattr(module,class_name)(module.atoms).to(device=module.device,dtype=module.dtype).eval()
                return export_compiled_model(compiled_model,module.atoms,request,build,overwrite=overwrite)
        finally:
            sys.modules.pop(module_name,None)
