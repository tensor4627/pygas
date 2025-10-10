import torch
import numpy as np
from base.utils import WindowArray

class ModifyBase(torch.nn.Module):
    def __init__(self, device,dtype):
        self.device = device
        self.dtype = dtype
        super().__init__()
class CVPCAReschdule(torch.nn.Module):
    def __init__(self, unbias_path, k_nums,cv_dims,cv_list_start = 1,device = torch.device('cuda'),dtype = torch.double):
        super().__init__()
        try:
            unbias_cv_traj = torch.from_numpy(np.loadtxt(unbias_path)[:,cv_list_start:cv_list_start+cv_dims]).to(device).to(dtype)
        except Exception as e:
            print(e)
            raise FileExistsError("No file named"+unbias_cv_traj+"in GAS directory.")

        mean = unbias_cv_traj.mean(dim=0)
        std = unbias_cv_traj.std(dim=0)
        cv_std = (unbias_cv_traj-mean)/std

        cov_matrix = torch.mm(cv_std.T, cv_std) / (cv_std.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
        sorted_indices = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        W = eigenvectors[:, :k_nums]
        
        self.weight = W
        self.mean = mean
        self.std = std
    
    @classmethod
    def from_dict(cls, dicts):
        if "cv_begin_idx" in dicts["CVPCA"]:
            cv_begin = dicts["CVPCA"]["cv_begin_idx"]
        else:
            cv_begin = 1
        return cls(
            unbias_path = dicts["CVPCA"]["path"],
            cv_dims = dicts["Settings"]["cv_size"],
            k_nums = dicts["CVPCA"]["k"],
            cv_list_start = cv_begin,
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def forward(self,cvs:torch.Tensor):
        weight = self.weight
        cvs_std = (cvs-self.mean)/self.std
        ret = cvs_std@weight
        return ret
    
class ReweightingWTMetadNumpy:
    def __init__(self,weight,sigma,bias_factor,temper,gaussian_path,inte_point,dim=1,end=-1):
        self.gamma = bias_factor
        self.gaussian = np.expand_dims(np.loadtxt(gaussian_path,usecols=range(dim+1))[:end],-1)#(num,dim,1)
        self.w = weight
        self.sg= sigma
        self.T =temper
        self.dim = dim
        self.kb = 8.617343E-5 #eV/K
        self.inte_point = inte_point #(cv_size,p_num)
        self.delta_T = self.T*(self.gamma-1)

    def _next_bias(self,now_bias,cv:np.ndarray,idx):
        
        cv.reshape(self.dim,-1)
        delta_cv = self.gaussian[:idx,:]-np.expand_dims(cv,0)#(num,dim,p_num)
        multi_dim_gaussians = delta_cv**2/(2*self.sg)
        gaussians = np.sum(multi_dim_gaussians,1) #shape = (saved_cv_nums,cv_size,p_num)->(saved_cv_nums,p_num)
        ord_bias = np.sum(self.w*(np.exp(-gaussians)),0) #(p_num)
        well_temper = torch.exp(-now_bias/(self.kb*self.T*(self.gamma-1)))
        return well_temper*ord_bias #(p_num)


    def calculate_wt_bias(self,cv):
        bias= np.zeros((cv.shape[1],))
        for i in range(self.gaussian.shape[0]):
            bias = self._next_bias(bias,cv,i)
        return bias
    
    def log_integrate(self):
        mat = np.exp(self.gamma*self.calculate_wt_bias(self.inte_point)/(self.kb*self.delta_T))
        return np.log(np.sum(mat))
    
    def reweight_Free_Energy(self):
        primary = self.gamma*self.calculate_wt_bias(self.inte_point)/(self.kb*self.delta_T)
        parity = np.log(np.sum(primary))

        fes = (1/(self.kb*self.T))-primary+parity
        return fes
    
class PeriodicDistance(ModifyBase):
    def __init__(self,device,dtype):
        super().__init__(device,dtype)

    def forward(self,pointsA:torch.Tensor,pointsB:torch.Tensor,cell:torch.Tensor):
        return self.minimum_image_distance_triclinic(points_a=pointsA,points_b=pointsB,lattice_vectors=cell)
    
    def minimum_image_distance_triclinic(self,points_a, points_b, lattice_vectors):
        """
        计算在非正交晶格下两个点集之间的最短距离。

        参数：
        points_a: Tensor, 形状为 (N, 3)
        points_b: Tensor, 形状为 (N, 3)
        lattice_vectors: Tensor, 形状为 (3, 3)，晶格基矢量组成的矩阵

        返回：
        distances: Tensor, 形状为 (N,)
        """
        delta = points_b - points_a  # (N, 3)
        delta_frac = torch.linalg.solve(lattice_vectors.T, delta.T).T  # (N, 3)
        delta_frac = delta_frac-torch.round(delta_frac)
        delta_cart = delta_frac @ lattice_vectors  # (N, 3)
        # distances = torch.norm(delta_cart, dim=1)  # (N,)
        return delta_cart
    

class ReweightingWTMetaD:
    def __init__(self,mtbias:torch.nn.Module,gaussians_path,zone:torch.Tensor,info_dicts,device,dtype,dim):
        self.mtbias = mtbias
        self.gaussians = torch.from_numpy(np.loadtxt(gaussians_path)).to(device).to(dtype)
        self.bias_traj = self.gaussians[:,0]
        self.cv_traj = self.gaussians[:,1:]
        self.zone = zone.to(device).to(dtype)
        self.bias_zone = torch.zeros_like(self.zone)
        self.gamma = info_dicts["bias_factor"]
        self.delta_T = (self.gamma-1)*info_dicts["temper"]
        self.kb = 8.617343E-5 #eV/K
        self.dim = dim
        self.temper = info_dicts["temper"]

    def _calculate_bias_in_zone(self):
        for i,point in enumerate(self.zone):
            self.bias_zone[i] = self.mtbias(point,self.cv_traj,self.bias_traj)

    def _reweighting_1d(self):
        primary = (self.bias_zone*self.gamma/(self.kb*self.delta_T)).reshape(-1)
        exp_fx = torch.exp(primary)
        x = self.zone.reshape(-1)
        intergral = torch.trapz(exp_fx,x)
        betaF = -primary+torch.log(intergral)
        FES = self.kb*self.temper*betaF
        return FES
    
    def calculate(self):
        self._calculate_bias_in_zone()
        if self.dim ==1:
            return self._reweighting_1d()
        if self.dim>1:
            return NotImplementedError

class Repulsion(torch.nn.Module):
    def __init__(self,device,dtype,rank,k:float,cutoff:float,idxA:torch.Tensor,idxB:torch.Tensor):
        super().__init__()
        self.rep = k
        self.device = device
        self.dtype = dtype
        self.rank = rank
        self.idxA = idxA.to(device).to(torch.long)
        self.idxB = idxB.to(device).to(torch.long)
        self.cutoff = cutoff
        self.pair_idx = torch.cartesian_prod(self.idxA,self.idxB)

    def _find_where_have_B_in_A(self,A:torch.Tensor,B:torch.Tensor):
        # 扩展维度使得可以广播
        A_expanded = A.unsqueeze(1)  # (N,1,2)
        B_expanded = B.unsqueeze(0)  # (1,M,2)

        # 比较所有二元组（自动广播），得到 (N,M) 布尔矩阵
        matches = (A_expanded == B_expanded).all(dim=2)  # (N,M)，每个元素是True或False

        # 对每一行判断是否有匹配（True）
        exists_in_B = matches.any(dim=1)  # (N,)

        # 找出存在的A的索引
        # matching_indices = exists_in_B.nonzero(as_tuple=False).squeeze(1)
        matching_indices = exists_in_B.nonzero()[:, 0]

        return matching_indices    
    
    def forward(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        select_rows = pcvector[self._find_where_have_B_in_A(side_array,self.pair_idx),:] #self-vector neglect because there's no bond to oneself 
        distance = select_rows.norm(2,1)
        bias = 1/2*self.rep*(torch.maximum(self.cutoff-distance,torch.zeros_like(distance)))**2
        return bias.sum()
        
class AdaptiveSigma(torch.nn.Module):
    def __init__(self,length:int,dt:float,interval:int,sigma_max:torch.Tensor,sigma_min:torch.Tensor,init_sigma:torch.Tensor,device,dtype,max_lag:int=2):
        super().__init__()
        self.max = sigma_max.to(device).to(dtype)
        self.min = sigma_min.to(device).to(dtype)
        self.sigma = init_sigma.to(device).to(dtype)
        self.device = device
        self.dtype = dtype
        self.dt = dt*interval
        self.interval = interval
        self.max_lag = max_lag
        self.window_array = WindowArray(length,dim = init_sigma.shape[0],device=device,dtype=dtype)

    @classmethod
    def from_dict(cls, dicts):
        if "MetaDGaussianBias" in dicts:
            init_sigma = dicts["MetaDGaussianBias"]["sigma"]
        elif "WTMetaDGaussianBias" in dicts:
            init_sigma = dicts["WTMetaDGaussianBias"]["sigma"]
        return cls(
            length = dicts["AdaptiveSigma"]["length"],
            sigma_max =dicts["AdaptiveSigma"]["max"],
            sigma_min =dicts["AdaptiveSigma"]["min"],
            interval =dicts["AdaptiveSigma"]["cv_storage_interval"],
            dt = dicts["AdaptiveSigma"]["simulation_dt"],
            max_lag = dicts["AdaptiveSigma"]["max_lag"],
            init_sigma=init_sigma,
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )
    
    def estimate_D_fit(self,traj: torch.Tensor, dt: float, max_lag: int = 2):
        """
        用多滞后 MSD vs time 线性拟合估计扩散系数 D（每维独立）。
        Args:
            traj: torch.Tensor, shape (N, d)，CV 轨迹按时间顺序排列。
            dt: float, 时间步长单位（如 ps）。
            max_lag: int or None, 最大滞后步数；若 None，则取 N//2；若 <2，则退回 lag-1 估计。
        Returns:
            D: torch.Tensor, shape (d,), 每个维度的扩散系数。
        """
        d = self.sigma.shape[0]
        # # 确定最大滞后
        # max_lag = N // 2 if max_lag is None else min(max_lag, N // 2)
        # if max_lag < 2:
        #     # 退回到 lag-1
        #     diffs = traj[1:] - traj[:-1]            # (N-1, d)
        #     msd1 = diffs.pow(2).mean(dim=0)         # (d,)
        #     return msd1 / (2.0 * dt)

        # 计算多个滞后 MSD
        # lags = 1,2,...,max_lag
        lags = torch.arange(1, max_lag + 1, device=traj.device)
        # msds: (max_lag, d)
        msds = torch.zeros(size=(max_lag,self.sigma.shape[0]),device=self.device,dtype=self.dtype)
        for lag in lags:
            disp = traj[lag:] - traj[:-lag]        # (N-lag, d)
            msds[lags-1] = disp.pow(2).mean(dim=0)
        # msds = torch.stack(msd_list, dim=0)        # (max_lag, d)

        # 线性拟合 MSD = slope * t + intercept, slope = 2*D
        t = (lags.double() * dt).unsqueeze(1)       # (max_lag,1)
        A = torch.cat([t, torch.ones_like(t)], dim=1)  # (max_lag,2)
        # 正规方程： coeffs = (A^T A)^{-1} A^T y
        ATA = A.T @ A                              # (2,2)
        ATA_inv = torch.inverse(ATA)               # (2,2)
        AT = A.T                                  # (2, max_lag)
        D_list = torch.zeros(size=(d,),device=self.device,dtype=self.dtype)
        for i in range(d):
            y = msds[:, i].unsqueeze(1)            # (max_lag,1)
            coeffs = ATA_inv @ (AT @ y)            # (2,1): [slope; intercept]
            slope = coeffs[0, 0]
            D_list[i]=(slope / 2.0)
        return D_list  # (d,)
    
    def _calculate_sigma(self,traj: torch.Tensor):
        D = self.estimate_D_fit(traj,dt=self.dt,max_lag=self.max_lag)
        D_clamped = torch.clamp(D, min=0.0)
        sigma = torch.sqrt(2.0 * D_clamped * self.dt)
        sigma = torch.clamp(sigma, min=self.min)
        sigma = torch.clamp(sigma, max=self.max)
        return sigma
    
    def save_cv(self,cv:torch.Tensor):
        self.window_array.add_a_data(cv)

    def _get_traj(self):
        return self.window_array.get_arrays()

    def get_sigma(self):
        return self._calculate_sigma(self._get_traj())