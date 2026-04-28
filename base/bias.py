import torch

class Bias(torch.nn.Module):
    def __init__(self):
        super().__init__()

class MetaDGaussianBias(Bias):
    def __init__(self,sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,clamp_factor:float=5):
        super().__init__()
        self.register_buffer("sigma",sigma.flatten())
        self.register_buffer("weight",weight.flatten())
        self.register_buffer("scale",scale.flatten())
        self.register_buffer("sigma2",self.sigma**2)
        self.clamp = clamp_factor**2
        self.register_buffer("valuable_cv_idx", self.scale.nonzero().reshape(-1))
        self.register_buffer("val_sigma", self.sigma[self.valuable_cv_idx])
        self.register_buffer("val_sigma2", self.val_sigma**2)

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
            clamp_factor = clamp)
    
    def get_sigma(self):
        return self.sigma
    
    def gaussian_clamp(self,gaussians):
        countable_gaussians_mask = gaussians<self.clamp
        countable_gaussians = gaussians[countable_gaussians_mask]
        return countable_gaussians, countable_gaussians_mask

    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        safe_val_delta_cv = safe_delta_cv[:,self.valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*self.val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        # gaussians, countable_gaussians_mask = self.gaussian_clamp(gaussians)
        ord_biases = self.weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class MetaDPDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,pdl:torch.Tensor,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,clamp_factor)
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0",torch.mean(self.pdl,1))
        self.register_buffer("smax",self.pdl[:,1]-self.pdl[:,0])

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
            pdl = dicts["MetaDGaussianBias"]["cv_wrap"],        
            clamp_factor = clamp)

    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        safe_delta_cv_pd = safe_delta_cv-self.smax*torch.round((safe_delta_cv-self.s0)/self.smax)
        safe_val_delta_cv = safe_delta_cv_pd[:,self.valuable_cv_idx]
        multi_dim_gaussians = safe_val_delta_cv**2/(2*self.val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        # gaussians, _ = self.gaussian_clamp(gaussians)
        ord_biases = self.weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class WTMetaDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,clamp_factor)
        self.bias_factor = bias_factor
        self.temper = temp
        self.kb = 8.617343E-5 #eV/K


    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["WTMetaDGaussianBias"]:
            scale = dicts["WTMetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones((dicts["Settings"]["device"],),device=dicts["Settings"]["device"],dtype=dicts["Settings"]["dtype"])
        if "clamp_factor" in dicts["WTMetaDGaussianBias"]:
            clamp = dicts["WTMetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["WTMetaDGaussianBias"]["sigma"],
            weight = dicts["WTMetaDGaussianBias"]["weight"],
            scale = scale,            
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            clamp_factor = clamp)

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()
    

class FFWTPDMetaDGaussianBias(WTMetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,pdl:torch.Tensor,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__(sigma,weight,scale,temp,bias_factor,clamp_factor)
        self.kb = 8.617343E-5 #eV/K
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0", torch.mean(self.pdl,1))
        self.register_buffer("smax", self.pdl[:,1]-self.pdl[:,0])


    @classmethod
    def from_dict(cls, dicts):
        if "scale" in dicts["WTMetaDGaussianBias"]:
            scale = dicts["WTMetaDGaussianBias"]["scale"]
        else:
            scale = torch.ones((dicts["Settings"]["device"],),device=dicts["Settings"]["device"],dtype=dicts["Settings"]["dtype"])
        if "clamp_factor" in dicts["WTMetaDGaussianBias"]:
            clamp = dicts["WTMetaDGaussianBias"]["clamp_factor"]
        else:
            clamp = 5 # 5*sigma,witch means 1μs MetaD with pace=500, Gaussian Weight = 100eV will have a maximum loss less than 1meV
            #
        return cls(
            sigma  = dicts["WTMetaDGaussianBias"]["sigma"],
            weight = dicts["WTMetaDGaussianBias"]["weight"],
            scale = scale,            
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            pdl = dicts["WTMetaDGaussianBias"]["cv_wrap"],
            clamp_factor = clamp)

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        safe_delta_cv_pd = safe_delta_cv-self.smax*torch.round((safe_delta_cv-self.s0)/self.smax) 
        safe_val_delta_cv = safe_delta_cv_pd[:,self.valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*self.val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = self.weight*(torch.exp(-gaussians))
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()


class FlexibleWallBias(Bias):
    def __init__(self, lowerbound:torch.Tensor, upbound:torch.Tensor,lowerk:torch.Tensor, upk:torch.Tensor,lstep:torch.Tensor,rstep:torch.Tensor,interval:int,device, dtype,lgrow:int=0,ugrow:int=0):
        super().__init__()
        self.register_buffer("lowerbound", lowerbound)
        self.register_buffer("upbound", upbound)
        self.register_buffer("lowerk", lowerk)
        self.register_buffer("upk", upk)
        self.register_buffer("lstep", lstep)
        self.register_buffer("rstep", rstep)
        self.interval = interval
        self.lgrow = lgrow
        self.ugrow = ugrow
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
            dtype = dicts["Settings"]["dtype"],
            lgrow = dicts["FlexibleWallBias"]["lgrow"],
            ugrow = dicts["FlexibleWallBias"]["ugrow"],)
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        lower = self.lowerbound+cv_traj.shape[0]*self.lstep
        uper = self.upbound+cv_traj.shape[0]*self.rstep
        lowerk = self.lowerk*(1+cv_traj.shape[0]*self.lgrow)
        upk = self.upk*(1+cv_traj.shape[0]*self.ugrow)
        biasl = 0.5*lowerk*torch.minimum(cv-lower,torch.zeros_like(cv))**2
        biasr = 0.5*upk*torch.minimum(uper-cv,torch.zeros_like(cv))**2
        return (biasl+biasr).sum()