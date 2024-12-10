import torch
from typing import Dict
class TorchMetaD(torch.nn.Module):
    def __init__(self, dicts):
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
        metad_bias.backward()
        forces = positions.grad
        virial = cell.grad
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
        input_dicts["cv"]=now_cv
        input_dicts["forces"]=forces
        input_dicts["virial"]=virial
        input_dicts["bias"]=bias
        
        return input_dicts