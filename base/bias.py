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
    
class MetaDPDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,periodic_length:torch.Tensor,device,dtype,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2
        self.pdl = periodic_length.to(device).to(dtype).reshape(-1,2)
        self.s0 = torch.mean(self.pdl,1)
        self.smax= self.pdl[:,1]-self.pdl[:,0]
    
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
            periodic_length = dicts["MetaDGaussianBias"]["cv_wrap"],
            clamp_factor = clamp)
    
    def get_sigma(self):
        return self.sigma

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        delta_cv = (cv.unsqueeze(0)-cv_traj)
        delta_cv_pd = delta_cv-self.smax*torch.round((delta_cv-self.s0)/self.smax) 
        multi_dim_gaussians = delta_cv_pd**2/(2*self.sigma2.unsqueeze(0))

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
        return self.weight*(torch.exp(-gaussians)).sum()


class FlexibleWallBias(torch.nn.Module):
    def __init__(self, lowerbound:torch.Tensor, upbound:torch.Tensor,lowerk:torch.Tensor, upk:torch.Tensor,lstep:torch.Tensor,rstep:torch.Tensor,interval:int,device, dtype,lgrow:int=0,ugrow:int=0):
        super().__init__()
        self.lowerbound = lowerbound.to(device).to(dtype)
        self.upbound = upbound.to(device).to(dtype)
        self.lowerk = lowerk.to(device).to(dtype)
        self.upk = upk.to(device).to(dtype)
        self.lstep = lstep.to(device).to(dtype)
        self.rstep = rstep.to(device).to(dtype)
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
    



class FastWTMetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype,temp,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2
        self.clamp_factor = clamp_factor
        self.bias_factor = bias_factor
        self.dtype = dtype
        self.device = device
        self.temper = temp
        self.valuable_cv_idx = self.scale.nonzero()
        self.val_sigma = self.sigma[self.valuable_cv_idx]
        self.val_sigma2 = self.val_sigma**2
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
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            clamp_factor = clamp)

    def get_sigma(self):
        return self.sigma

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        bias = 0*cv.sum()
        safe_cv_traj = torch.cat((cv.unsqueeze(0),cv_traj),dim=0)
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        safe_val_delta_cv = safe_delta_cv[:,self.valuable_cv_idx]

        clamp_distance = torch.norm((safe_val_delta_cv)/self.val_sigma.unsqueeze(0),dim=1).detach()
        near_cv_traj_mask = clamp_distance<self.clamp
        near_val_delta_cv = safe_val_delta_cv[near_cv_traj_mask,:]
        # print(near_val_delta_cv.shape[0]-1)
        for i in torch.arange(near_val_delta_cv.shape[0]):
            bias_d = bias.detach()
            bias = bias+self._calculate_next_wt_bias(i,near_val_delta_cv,bias_d)
        return bias

    def _calculate_next_wt_bias(self,idx:int,delta_cv_traj:torch.Tensor,bias_idx:torch.Tensor):
        delta_cv = delta_cv_traj[1:idx,:]
        multi_dim_gaussians = delta_cv**2/(2*self.val_sigma2.unsqueeze(0))
        gaussians = torch.sum(self.scale.unsqueeze(0)*multi_dim_gaussians,1) #shape = (saved_cv_nums,cv_size)->(saved_cv_nums)
        ord_bias = self.weight*(torch.exp(-gaussians)).sum()

        well_temper = torch.exp(-bias_idx/(self.kb*self.temper*(self.bias_factor-1)))

        return well_temper*ord_bias
    

class FFWTMetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype,temp,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2
        self.clamp_factor = clamp_factor
        self.bias_factor = bias_factor
        self.dtype = dtype
        self.device = device
        self.temper = temp
        self.valuable_cv_idx = self.scale.nonzero().reshape(-1)
        self.val_sigma = self.sigma[self.valuable_cv_idx]
        self.val_sigma2 = self.val_sigma**2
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
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            clamp_factor = clamp)

    def get_sigma(self):
        return self.sigma

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        safe_val_delta_cv = safe_delta_cv[:,self.valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*self.val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = self.weight*(torch.exp(-gaussians))
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()
    

class FFWTPDMetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype,temp,pdl:torch.Tensor,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2
        self.clamp_factor = clamp_factor
        self.bias_factor = bias_factor
        self.dtype = dtype
        self.device = device
        self.temper = temp
        self.valuable_cv_idx = self.scale.nonzero().reshape(-1)
        self.val_sigma = self.sigma[self.valuable_cv_idx]
        self.val_sigma2 = self.val_sigma**2
        self.kb = 8.617343E-5 #eV/K
        self.pdl = pdl.to(device).to(dtype).reshape(-1,2)
        self.s0 = torch.mean(self.pdl,1)
        self.smax= self.pdl[:,1]-self.pdl[:,0]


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
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            pdl = dicts["WTMetaDGaussianBias"]["cv_wrap"],
            clamp_factor = clamp)

    def get_sigma(self):
        return self.sigma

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

class WTMetaDGaussianBias(torch.nn.Module):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,device,dtype,temp,bias_factor:float=1000,clamp_factor:float=5):
        super().__init__()
        self.sigma = sigma.to(device).to(dtype).flatten()
        self.weight = weight.to(device).to(dtype)
        self.sigma2 = self.sigma**2
        self.scale = scale.to(device).to(dtype).flatten()
        self.clamp = clamp_factor**2
        self.bias_factor = bias_factor
        self.dtype = dtype
        self.device = device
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
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
            bias_factor = dicts["WTMetaDGaussianBias"]["bias_factor"],
            temp = dicts["WTMetaDGaussianBias"]["temp"],
            clamp_factor = clamp)

    def get_sigma(self):
        return self.sigma

    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        bias = 0*cv.sum()
        for i in torch.arange(cv_traj.shape[0]):
            bias_d = bias.detach()
            bias = self._calculate_next_wt_bias(cv,i,cv_traj,bias_d)
        return bias

    def _calculate_next_wt_bias(self,cv:torch.Tensor,idx:int,cv_traj:torch.Tensor,bias_idx:torch.Tensor):
        delta_cv = cv_traj[:idx,:]-cv.unsqueeze(0)
        multi_dim_gaussians = delta_cv**2/(2*self.sigma2.unsqueeze(0))

        gaussians = torch.sum(self.scale.unsqueeze(0)*multi_dim_gaussians,1) #shape = (saved_cv_nums,cv_size)->(saved_cv_nums)
        exp_mask = gaussians<self.clamp
        cutoff_gaussians = gaussians[exp_mask]
        ord_bias = self.weight*(torch.exp(-cutoff_gaussians)).sum()

        well_temper = torch.exp(-bias_idx/(self.kb*self.temper*(self.bias_factor-1)))

        return well_temper*ord_bias
    
