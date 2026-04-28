import torch
from base.bias import *
from typing import Dict


def _parse_base_attrs(dicts: dict) -> dict:
    info = dicts.get("Info", {})
    result: dict = {
        "bias_cutoff": info.get("bias_cutoff", 1e-42),
        "bias_upbound": info.get("bias_upbound", 1e84),
    }
    return result


class MetaDProcedure(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", torch.tensor([0, 4, 8, 1, 2, 5, 3, 6, 7], dtype=torch.long))
        self.bias_cutoff: float = attrs["bias_cutoff"]
        self.bias_upbound: float = attrs["bias_upbound"]
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias,now_cv = self._cal_bias(positions,cell,side_array,cv_traj)
        metad_bias = torch.clamp(metad_bias,min=self.bias_cutoff,max=self.bias_upbound)-self.bias_cutoff
        metad_bias.backward()
        forces = - positions.grad
        virial = cell.T @ (-cell.grad)
        bias = metad_bias.detach().clone()

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class AddForce(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.register_buffer("reschedule_idx", attrs["reschedule_idx"])
        self.bias_cutoff: float = attrs["bias_cutoff"]
        self.bias_upbound: float = attrs["bias_upbound"]
        self.cv_size: int = dicts["Settings"]["cv_size"]

    # overload _cal_bias to define your compute graph
    def _add_force(self,pos,cell):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        # cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]
        idx = input_dicts["saved_cv_nums"]
        forces,virial = self._add_force(positions,cell)

        input_dicts["cv_now"]=torch.zeros((self.cv_size,),device=positions.device,dtype=positions.dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]= torch.tensor(0.,device=positions.device,dtype=positions.dtype)
        
        return input_dicts
    
class WTMetaDProcedure(MetaDProcedure):
    def __init__(self, dicts):
        super().__init__(dicts)
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj,bias_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]
        bias_traj = input_dicts["bias_traj"][:input_dicts["saved_cv_nums"]]

        metad_bias,now_cv= self._cal_bias(positions,cell,side_array,cv_traj,bias_traj)
        metad_bias = torch.clamp(metad_bias,min=self.bias_cutoff,max=self.bias_upbound)-self.bias_cutoff
        metad_bias.backward()
        forces = - positions.grad
        virial = cell.T @ (-cell.grad)
        bias = metad_bias.detach().clone()

        now_cv = now_cv.view(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    
class TorchPathSampling(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
        attrs = _parse_base_attrs(dicts)
        self.reschedule_idx = attrs["reschedule_idx"]
    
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