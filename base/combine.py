import torch
from base.bias import *
from typing import Dict
class TorchMetaD(torch.nn.Module):
    def __init__(self, dicts):
        self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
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
        self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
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
        self.device = dicts["Settings"]["device"]
        self.dtype = dicts["Settings"]["dtype"]
        self.cv_size = dicts["Settings"]["cv_size"]
        super().__init__()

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

        input_dicts["cv_now"]=torch.zeros((self.cv_size,),device=self.device,dtype=self.dtype)
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]= torch.tensor(0.,device=self.device,dtype=self.dtype)
        
        return input_dicts
    

class TorchMetaDObs(torch.nn.Module):
    def __init__(self, dicts):
        self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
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
        virial = cell.T @ (-cell.grad)
        bias = metad_bias.detach().clone()

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        input_dicts["cv_obs"]=cv_obs
        
        return input_dicts



class TorchMetaCell(torch.nn.Module):
    def __init__(self, dicts):
        # self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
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
        self.pressure = dicts["Info"]["pressure"]
        self.delta_L = dicts["Info"]["delta_L"]
        super().__init__()
    
    # overload _cal_bias to define your compute graph
    def _cal_bias(self,cell,cv_traj):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        cell = input_dicts["cell"].clone().flatten().requires_grad_(True)#xx xy xz yx yy yz zx zy zz
        cv_traj = input_dicts["cv_traj"][:input_dicts["saved_cv_nums"],:]

        metad_bias,pressure,delta_L= self._cal_bias(cell,cv_traj)
        metad_bias = torch.clamp(metad_bias,min=self.bias_cutoff,max=self.bias_upbound)-self.bias_cutoff
        metad_bias.backward()
        cell_force = -cell.grad
        bias = metad_bias.detach().clone()

        input_dicts["cell_force"]=cell_force.reshape(3,3)
        input_dicts["pressure"]=pressure.reshape(3,3)
        input_dicts["delta_L"]=delta_L
        input_dicts["bias"]=bias
        
        return input_dicts
    
class TorchWTMetaD(torch.nn.Module):
    def __init__(self, dicts):
        self.device = dicts["Settings"]["device"]
        self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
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

        if len(now_cv.shape)<1:
            now_cv = now_cv.unsqueeze(-1)
        input_dicts["cv_now"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial.flatten()[self.reschedule_idx]
        input_dicts["bias"]=bias
        
        return input_dicts
    

class TorchPathSampling(torch.nn.Module):
    def __init__(self, dicts):
        self.reschedule_idx = torch.tensor([0,4,8,1,2,5,3,6,7],dtype=torch.long,device=dicts["Settings"]["device"])
        if "Info" in dicts:
            pass
        super().__init__()
    
    # overload _cal_bias to define your compute graph
    def _cal_commitor(self,pos,cell,side_array):
        raise NotImplementedError
    
    def forward(self,input_dicts:Dict[str,torch.Tensor]):
        positions = input_dicts["positions"].clone()#.requires_grad_(True)
        cell = input_dicts["cell"].clone()#.requires_grad_(True)
        side_array = input_dicts["side_array"].requires_grad_(False).to(torch.int64)
        
        status,commitor = self._cal_commitor(positions,cell,side_array)
        # print(commitor)
        # if len(commitor)<1:
        #     commitor = commitor.unsqueeze(-1)
        input_dicts["commitor"]=commitor
        input_dicts["status"]=status

        return input_dicts