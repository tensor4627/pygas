import torch
from typing import Dict

class GASSwitch(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward():
        return NotImplementedError
    
class Mean(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,cv:torch.Tensor):
        return cv.mean()


class MoreThanCubic(torch.nn.Module):
    def __init__(self,d0,dmax):
        super().__init__()
        self.d0 = d0
        self.dmax = dmax

    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.dmax-self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        return 1-(2*ratio+1)*(ratio-1)**2
    
class LessThanCubic(torch.nn.Module):
    def __init__(self,d0,dmax):
        super().__init__()
        self.d0 = d0
        self.dmax = dmax

    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.dmax-self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        return (2*ratio+1)*(ratio-1)**2

class LessThanRational(torch.nn.Module):
    def __init__(self, d0, r0,nn=6,mm=12,cutoff =5):
        super().__init__()
        self.d0 = d0
        self.r0 = r0
        self.nn = nn
        self.mm = mm
        self.cutoff = cutoff
        ratio_c = max((self.cutoff-self.d0)/(self.r0), 0.)
        self.s_c = (1-ratio_c**self.nn)/(1-ratio_c**self.mm)
    
    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.r0)
        ratio = torch.clamp(ratio, 0.0)
        switch = (1-ratio**self.nn)/(1-ratio**self.mm)
        s_cut = (switch-self.s_c)/(1-self.s_c)
        return s_cut

class LessThanRationalProtect(torch.nn.Module):
    def __init__(self, d0, r0,nn=6,cutoff =5):
        super().__init__()
        self.d0 = d0
        self.r0 = r0
        self.nn = nn
        self.cutoff = cutoff
        ratio_c = max((self.cutoff-self.d0)/(self.r0), 0.)
        self.s_c = 1./(1+ratio_c**self.nn)
    
    def forward(self,cv:torch.Tensor):
        ratio = (cv-self.d0)/(self.r0)
        ratio = torch.clamp(ratio,min=0.)
        switch = 1./(1+ratio**self.nn)
        s_cut = (switch-self.s_c)/(1-self.s_c)
        s_cut = torch.where(cv > self.cutoff, torch.zeros_like(s_cut), s_cut)
        return  torch.clamp(s_cut, min=0., max=1.)

class Minimum1D(torch.nn.Module):
    def __init__(self,beta):
        super().__init__()
        self.beta=beta
    
    def forward(self,cv:torch.Tensor):
        exp_beta_d_cv_sum = torch.exp(self.beta/cv).sum()
        tmp = (self.beta)/(torch.log(exp_beta_d_cv_sum))
        return tmp


class SoftMin(torch.nn.Module):
    """Smooth approximation of min(x) using -1/λ * log Σ exp(-λ x)."""
    def __init__(self, lam: float = 10.0, dim: int = -1):
        super().__init__()
        self.lam = lam
        self.dim = dim          # over which dimension to take softmin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -torch.logsumexp(-self.lam * x, dim=self.dim) / self.lam