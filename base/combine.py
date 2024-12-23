import torch
from base.bias import *
from typing import Dict
class TorchMetaD(torch.nn.Module):
    def __init__(self, dicts):
        self.reshecdule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
        if "Info" in dicts:
            if "bias_cutoff" in dicts["Info"]:
                self.bias_cutoff = dicts["Info"]["bias_cutoff"]
            else:
                self.bias_cutoff = 1e-42
            if "bias_upbound" in dicts["Info"]:
                self.bias_upbound = dicts["Info"]["bias_upbound"]
            else:
                self.bias_upbound = 1e84
        else:
            self.bias_cutoff = 1e-42
            self.bias_upbound = 1e84
        super().__init__()
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias,now_cv= self._cal_bias(positions,cell,side_array,cv_traj)
        metad_bias = torch.clamp(metad_bias,min=self.bias_cutoff,max=self.bias_upbound)-self.bias_cutoff
        metad_bias.backward()
        forces = -positions.grad
        virial = -cell.grad
        # Check if gradients exist for positions and cell
        if forces is not None:
            forces = forces.detach().clone()
        else:
            forces = torch.zeros_like(positions)  # or handle as needed, e.g., zero-gradient

        if virial is not None:
            virial = cell.grad.detach().clone()
        else:
            virial = torch.zeros_like(cell)  # similarly for cell gradients
        bias = metad_bias.detach().clone()

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reshecdule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts

class TorchMetaDObs(torch.nn.Module):
    def __init__(self, dicts):
        self.reshecdule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
        if "Info" in dicts:
            if "bias_cutoff" in dicts["Info"]:
                self.bias_cutoff = dicts["Info"]["bias_cutoff"]
            else:
                self.bias_cutoff = 1e-42
            if "bias_upbound" in dicts["Info"]:
                self.bias_upbound = dicts["Info"]["bias_upbound"]
            else:
                self.bias_upbound = 1e84
        else:
            self.bias_cutoff = 1e-42
            self.bias_upbound = 1e84
        super().__init__()
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias,now_cv,cv_obs= self._cal_bias(positions,cell,side_array,cv_traj)
        metad_bias = torch.clamp(metad_bias,min=self.bias_cutoff,max=self.bias_upbound)-self.bias_cutoff
        metad_bias.backward()
        forces = -positions.grad
        virial = -cell.grad
        # Check if gradients exist for positions and cell
        if forces is not None:
            forces = forces.detach().clone()
        else:
            forces = torch.zeros_like(positions)  # or handle as needed, e.g., zero-gradient

        if virial is not None:
            virial = cell.grad.detach().clone()
        else:
            virial = torch.zeros_like(cell)  # similarly for cell gradients
        bias = metad_bias.detach().clone()

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reshecdule_idx]
        input_dicts["bias"]=bias
        input_dicts["cv_obs"]=cv_obs
        
        return input_dicts



class TorchMetaOpt(torch.nn.Module):
    def __init__(self, dicts):
        super().__init__()
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,pos,cell,side_array,cv_traj):
        raise NotImplementedError
    
    # def _cal_opt_param(self,metaOpt:MetaDGaussianBias,cv:torch.Tensor,cv_traj:torch.Tensor):
    #     d_cv = cv.detach().clone().requires_grad_(True)
    #     sigma = metaOpt.get_sigma()
    #     cv_bias = metaOpt.forward(d_cv,cv_traj)
    #     cv_bias.backward()
    #     p_cv = d_cv.grad
    #     delta_cv_save = sigma*p_cv/p_cv.norm()
    #     return delta_cv_save

    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone().requires_grad_(True)
        cell = input_dicts["cell"].clone().requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias,now_cv,delta_cv_save= self._cal_bias(positions,cell,side_array,cv_traj)
        metad_bias.backward()
        forces = -positions.grad
        virial = -cell.grad
        # Check if gradients exist for positions and cell
        if forces is not None:
            forces = forces.detach().clone()
        else:
            forces = torch.zeros_like(positions)  # or handle as needed, e.g., zero-gradient

        if virial is not None:
            virial = cell.grad.detach().clone()
        else:
            virial = torch.zeros_like(cell)  # similarly for cell gradients
        bias = metad_bias.detach().clone()

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)

        input_dicts["cv_now"]=now_cv
        input_dicts["delta_cv_save"]= delta_cv_save
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial
        input_dicts["bias"]=bias
        
        return input_dicts