import torch
from typing import Dict

class GASSwitch(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @classmethod
    def from_dict(cls,dicts):
        return cls()
    
    def forward():
        return NotImplementedError
    
class Mean(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @classmethod
    def from_dict(cls,dicts):
        return cls()

    def forward(self,cv:torch.Tensor):
        return cv.mean()


class MoreThanCubic(torch.nn.Module):
    def __init__(self,d0,dmax):
        super().__init__()
        self.d0 = d0
        self.dmax = dmax

    @classmethod
    def from_dict(cls,dicts):
        return cls(
            dicts["MoreThanCubic"]["d0"],
            dicts["MoreThanCubic"]["dmax"]
        )
    
    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.dmax-self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        return 1-(2*ratio+1)*(ratio-1)**2
    
class LessThanCubic(torch.nn.Module):
    def __init__(self,d0,dmax):
        super().__init__()
        self.d0 = d0
        self.dmax = dmax

    @classmethod
    def from_dict(cls,dicts):
        return cls(
            dicts["LessThanCubic"]["d0"],
            dicts["LessThanCubic"]["dmax"]
        )
    
    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.dmax-self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        return (2*ratio+1)*(ratio-1)**2



SwitchDict={
    "Mean":Mean,
    "MoreThanCubic":MoreThanCubic,
    "LessThanCubic":LessThanCubic
}