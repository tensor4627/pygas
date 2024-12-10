import torch
class PCVectorLB(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    @classmethod
    def from_dict(cls, dicts):
        return cls()
    
    def forward(self,pos:torch.Tensor,side_array:torch.Tensor):
        side_start = side_array[:,0]
        side_end = side_array[:,1]
        pcvec = pos[side_end]-pos[side_start]
        return pcvec