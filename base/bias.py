import torch
class MetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2

    
    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["MetaDGaussianBias"]:
            scale = dicts["MetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones((dicts["Settings"]["device"],),device=dicts["Settings"]["device"],dtype=dicts["Settings"]["dtype"])
        if "clamp_factor" in dicts["MetaDGaussianBias"]:
            clamp = dicts["MetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["MetaDGaussianBias"]["sigma"],
            weight = dicts["MetaDGaussianBias"]["weight"],
            scale = scale,            
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
            clamp_factor = clamp)
    
    def get_sigma(self):
        return self.sigma

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        delta_cv = cv_traj-cv.unsqueeze(0)
        multi_dim_gaussians = delta_cv**2/(2*self.sigma2.unsqueeze(0))

        gaussians = torch.sum(self.scale.unsqueeze(0)*multi_dim_gaussians,1) #shape = (saved_cv_nums,cv_size)->(saved_cv_nums)
        exp_mask = gaussians<self.clamp
        cutoff_gaussians = gaussians[exp_mask]
        return self.weight*(torch.exp(-cutoff_gaussians)).sum()

class MetaOptGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype)
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype)
    
    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["MetaOptGaussianBias"]:
            scale = dicts["MetaOptGaussianBias"]["scale"]
        else:
            scale = torch.ones((dicts["Settings"]["device"],),device=dicts["Settings"]["device"],dtype=dicts["Settings"]["dtype"])
        return cls(
            sigma  = dicts["MetaOptGaussianBias"]["sigma"],
            weight = dicts["MetaOptGaussianBias"]["weight"],
            scale = scale,            
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"])
    
    def get_sigma(self):
        return self.sigma
    
    def _cal_opt_param(self,cv:torch.Tensor,cv_traj:torch.Tensor):
        d_cv = cv.detach().clone().requires_grad_(True)
        cv_bias = self.forward(d_cv,cv_traj)
        cv_bias.backward()
        p_cv = d_cv.grad
        delta_cv_save = -self.sigma*p_cv/p_cv.norm()
        return delta_cv_save

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        # in_exp = ((cv_traj-cv.unsqueeze(0))**2)/(2*self.sigma2)
        # in_exp = torch.clamp(in_exp,max = self.clamp)
        gaussians = torch.sum(-self.scale.unsqueeze(0)*((cv_traj-cv.unsqueeze(0))**2)/(2*self.sigma2),1)
        return self.weight*(torch.exp(gaussians)).sum()


class FlexibleWallBias(torch.nn.Module):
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
            dicts["FlexibleWallBias"]["lb"],
            dicts["FlexibleWallBias"]["ub"],
            dicts["FlexibleWallBias"]["lk"],
            dicts["FlexibleWallBias"]["uk"],
            dicts["FlexibleWallBias"]["lstep"],
            dicts["FlexibleWallBias"]["ustep"],
            dicts["FlexibleWallBias"]["interval"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"])
    
    def forward(self,cv:torch.Tensor)->torch.Tensor:
        if (self.interval>0 and self.step_count%self.interval==0):
            self.lowerbound+=self.lstep
            self.upbound+=self.rstep

        biasl = 0.5*self.lowerk*torch.min(cv-self.lowerbound,torch.zeros_like(cv))**2
        biasr = 0.5*self.upk*torch.min(self.upbound-cv,torch.zeros_like(cv))**2
        return (biasl+biasr).sum()

