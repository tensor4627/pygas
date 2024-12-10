import torch
class MetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,device,dtype):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype)
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            sigma  = dicts["MetaDGaussianBias"]["sigma"],
            weight = dicts["MetaDGaussianBias"]["weight"],            
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"])
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        return (self.weight * torch.exp(-((cv_traj-cv.unsqueeze(0))**2)/(2*self.sigma2)).sum(0)).sum()
    
class FlexibleUWallBias(torch.nn.Module):
    def __init__(self, lowerbound:torch.Tensor, upbound:torch.Tensor,lowerk:torch.Tensor, upk:torch.Tensor,lstep:torch.Tensor,rstep:torch.Tensor,interval:int,device, dtype):
        super().__init__()
        self.lowerbound = lowerbound.to(device).to(dtype)
        self.upbound = upbound.to(device).to(dtype)
        self.lowerk = lowerk.to(device).to(dtype)
        self.upk = upk.to(device).to(dtype)
        self.lstep = lstep.to(device).to(dtype)
        self.rstep = rstep.to(device).to(dtype)
        self.interval = interval
        self.step_count = 0
        
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            dicts["FlexibleUWallBias"]["lb"],
            dicts["FlexibleUWallBias"]["ub"],
            dicts["FlexibleUWallBias"]["lk"],
            dicts["FlexibleUWallBias"]["uk"],
            dicts["FlexibleUWallBias"]["lstep"],
            dicts["FlexibleUWallBias"]["rstep"],
            dicts["FlexibleUWallBias"]["interval"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"])
    
    def forward(self,cv:torch.Tensor)->torch.Tensor:
        if (self.interval>0 and self.step_count%self.interval==0):
            self.lowerbound+=self.lstep
            self.upbound+=self.rstep

        biasl = 0.5*self.lowerk*torch.min(cv-self.lowerbound,torch.zeros_like(cv))**2
        biasr = 0.5*self.upk*torch.min(self.upbound-cv,torch.zeros_like(cv))**2
        return (biasl+biasr).sum()

