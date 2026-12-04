"""Model procedures for the TorchScript sampling ABI."""

from typing import Dict, Optional

import torch


_VIRIAL_ORDER = (0, 4, 8, 1, 2, 5, 3, 6, 7)


def _bias_derivatives(bias: torch.Tensor, positions: torch.Tensor, cell: torch.Tensor):
    # Some valid biases depend on only one (or neither) of the geometry inputs.
    if not torch.is_grad_enabled():
        raise RuntimeError("MetaD forces require autograd during model evaluation")
    if bias.requires_grad:
        grads = torch.autograd.grad([bias], [positions, cell], allow_unused=True)
        grad_positions, grad_cell = grads[0], grads[1]
        forces = torch.zeros_like(positions) if grad_positions is None else -grad_positions
        virial = torch.zeros_like(cell) if grad_cell is None else cell.T @ (-grad_cell)
        return forces, virial
    return torch.zeros_like(positions), torch.zeros_like(cell)


class MetaDProcedure(torch.nn.Module):
    def __init__(
        self,
        *,
        cv_internal_dtype: Optional[torch.dtype] = None,
        bias_cutoff: float = 1e-42,
        bias_upbound: float = 1e84,
    ):
        super().__init__()
        self.register_buffer("reschedule_idx", torch.tensor(_VIRIAL_ORDER, dtype=torch.long))
        self.bias_cutoff = float(bias_cutoff)
        self.bias_upbound = float(bias_upbound)
        self.use_cv_internal_dtype = cv_internal_dtype is not None
        self.cv_internal_dtype = cv_internal_dtype or torch.float32

    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError

    def _clamp_metad_bias(self, metad_bias: torch.Tensor) -> torch.Tensor:
        min_bound = self.bias_cutoff
        max_bound = self.bias_upbound
        if metad_bias.dtype == torch.float32:
            if min_bound < -3.4028234663852886e38:
                min_bound = -3.4028234663852886e38
            if max_bound > 3.4028234663852886e38:
                max_bound = 3.4028234663852886e38
        return torch.clamp(metad_bias, min=min_bound, max=max_bound)-self.bias_cutoff
    
    def _evaluate_bias(self, positions, cell, side_array, cv_traj):
        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
            calc_cv_traj = cv_traj.to(dtype=self.cv_internal_dtype)
        else:
            calc_positions = positions
            calc_cell = cell
            calc_cv_traj = cv_traj

        metad_bias,now_cv = self._cal_bias(calc_positions,calc_cell,side_array,calc_cv_traj)
        metad_bias = self._clamp_metad_bias(metad_bias)
        return metad_bias, now_cv

    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].detach().clone().requires_grad_(True)
        cell = input_dicts["cell"].detach().clone().requires_grad_(True)
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias, now_cv = self._evaluate_bias(positions, cell, side_array, cv_traj)
        forces, virial = _bias_derivatives(metad_bias, positions, cell)
        bias = metad_bias.detach().clone().to(dtype=out_dtype)

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv.to(dtype=out_dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class AddForce(torch.nn.Module):
    def __init__(self, *, cv_size: int):
        super().__init__()
        self.register_buffer("reschedule_idx", torch.tensor(_VIRIAL_ORDER, dtype=torch.long))
        self.cv_size = cv_size

    # overload _cal_bias to define your compute graph
    def _add_force(self,pos,cell):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        forces,virial = self._add_force(positions,cell)

        input_dicts["cv_now"]=torch.zeros((self.cv_size,),device=positions.device,dtype=positions.dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]= torch.tensor(0.,device=positions.device,dtype=positions.dtype)
        
        return input_dicts
    
class WTMetaDProcedure(MetaDProcedure):
    def __init__(
        self,
        *,
        cv_internal_dtype: Optional[torch.dtype] = None,
        bias_cutoff: float = 1e-42,
        bias_upbound: float = 1e84,
        cast_history_internal_dtype: bool = True,
    ):
        super().__init__(
            cv_internal_dtype=cv_internal_dtype,
            bias_cutoff=bias_cutoff,
            bias_upbound=bias_upbound,
        )
        self.cast_history_internal_dtype = cast_history_internal_dtype

    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj,bias_traj):
        raise NotImplementedError
    
    def _evaluate_bias(self, positions, cell, side_array, cv_traj, bias_traj):
        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
            if self.cast_history_internal_dtype:
                calc_cv_traj = cv_traj.to(dtype=self.cv_internal_dtype)
                calc_bias_traj = bias_traj.to(dtype=self.cv_internal_dtype)
            else:
                calc_cv_traj = cv_traj
                calc_bias_traj = bias_traj
        else:
            calc_positions = positions
            calc_cell = cell
            calc_cv_traj = cv_traj
            calc_bias_traj = bias_traj

        metad_bias,now_cv= self._cal_bias(calc_positions,calc_cell,side_array,calc_cv_traj,calc_bias_traj)
        metad_bias = self._clamp_metad_bias(metad_bias)
        return metad_bias, now_cv

    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].detach().clone().requires_grad_(True)
        cell = input_dicts["cell"].detach().clone().requires_grad_(True)
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]
        bias_traj = input_dicts["bias_traj"][:input_dicts["saved_cv_nums"]]

        metad_bias, now_cv = self._evaluate_bias(positions, cell, side_array, cv_traj, bias_traj)
        forces, virial = _bias_derivatives(metad_bias, positions, cell)
        bias = metad_bias.detach().clone().to(dtype=out_dtype)

        now_cv = now_cv.view(-1).to(dtype=out_dtype)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class TorchPathSampling(torch.nn.Module):
    # overload _cal_bias to define your compute graph
    def _cal_commitor(self,pos,cell,side_array):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone()#.requires_grad_(True)
        cell = input_dicts["cell"].clone()#.requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        
        status,commitor = self._cal_commitor(positions,cell,side_array)
        input_dicts["commitor"]=commitor
        input_dicts["status"]=status

        return input_dicts

class CVOnlyProcedure(torch.nn.Module):
    def __init__(self, *, cv_internal_dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.use_cv_internal_dtype = cv_internal_dtype is not None
        self.cv_internal_dtype = cv_internal_dtype or torch.float32

    # overload _cal_cv to define your compute graph
    def _cal_cv(self,pos,cell,side_array):
        raise NotImplementedError

    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone()
        cell = input_dicts["cell"].clone()
        out_dtype = positions.dtype
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)

        if self.use_cv_internal_dtype:
            calc_positions = positions.to(dtype=self.cv_internal_dtype)
            calc_cell = cell.to(dtype=self.cv_internal_dtype)
        else:
            calc_positions = positions
            calc_cell = cell

        now_cv = self._cal_cv(calc_positions,calc_cell,side_array)

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv.to(dtype=out_dtype)
        # default forces and virial are zeros, since this module only calculates CVs
        input_dicts["forces"]=torch.zeros_like(positions)
        input_dicts["virial"]=torch.zeros((9,),device=positions.device,dtype=out_dtype)
        input_dicts["bias"]=torch.zeros((),device=positions.device,dtype=out_dtype)
        
        return input_dicts
