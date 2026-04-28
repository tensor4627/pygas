import torch
import numpy as np
from typing import Type
from ase import Atoms
from base.utils import get_pcvector


def make_example_input(
    atoms: Atoms,
    config: dict,
    cutoff: float,
    needs_bias_traj: bool = False,
) -> dict:
    """
    Build a test input dict for model smoke-testing.

    Parameters
    ----------
    atoms           : ASE Atoms for the simulation cell
    config          : multiConfig dict (must contain Settings.device/dtype/cv_size)
    cutoff          : neighbor-list cutoff in Angstrom
    needs_bias_traj : True for TorchWTMetaD subclasses
    """
    device  = config["Settings"]["device"]
    dtype   = config["Settings"]["dtype"]
    cv_size = config["Settings"]["cv_size"]
    _, side_array = get_pcvector(atoms, cutoff=cutoff, device=device, dtype=dtype)
    example: dict = {
        "positions":     torch.tensor(np.array(atoms.positions), device=device, dtype=dtype),
        "cell":          torch.tensor(np.array(atoms.cell),      device=device, dtype=dtype),
        "side_array":    side_array,
        "cv_traj":       torch.randn((10, cv_size), device=device, dtype=dtype),
        "saved_cv_nums": torch.tensor(5, device=device, dtype=torch.int),
    }
    if needs_bias_traj:
        example["bias_traj"] = torch.randn((10,), device=device, dtype=dtype)
    return example


def build_and_save(
    ModelClass: Type[torch.nn.Module],
    config: dict,
    save_path: str,
    atoms: Atoms,
    cutoff: float,
    needs_bias_traj: bool = False,
) -> None:
    """
    Instantiate ModelClass(config), JIT-script it, save to save_path,
    then run a smoke-test against both eager and scripted models.

    Parameters
    ----------
    ModelClass      : subclass of TorchMetaD / TorchWTMetaD / etc.
    config          : multiConfig dict
    save_path       : output .pt path
    atoms           : ASE Atoms for smoke-test input
    cutoff          : neighbor-list cutoff matching the model
    needs_bias_traj : True if ModelClass subclasses TorchWTMetaD
    """
    model = ModelClass(config)
    model.eval()
    scripted = torch.jit.script(model)
    scripted.save(save_path)

    example = make_example_input(atoms, config, cutoff, needs_bias_traj=needs_bias_traj)
    with torch.no_grad():
        out_e = model(example)
    out_s = torch.jit.load(save_path)(example)

    print(f"[pyGAS] saved: {save_path}")
    print(f"  eager    CV={out_e['cv_now'].tolist()}  bias={out_e['bias'].item():.6f}")
    print(f"  scripted CV={out_s['cv_now'].tolist()}  bias={out_s['bias'].item():.6f}")
