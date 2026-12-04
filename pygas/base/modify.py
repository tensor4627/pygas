import torch
import numpy as np

class ModifyBase(torch.nn.Module):
    def __init__(self, device,dtype):
        self.device = device
        self.dtype = dtype
        super().__init__()
class CVPCAProjection(torch.nn.Module):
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
        
        self.register_buffer("weight", W)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
    
    def forward(self,cvs:torch.Tensor):
        weight = self.weight
        cvs_std = (cvs-self.mean)/self.std
        ret = cvs_std@weight
        return ret
    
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
    

class Repulsion(torch.nn.Module):
    def __init__(self,device,dtype,rank,k:float,cutoff:float,idxA:torch.Tensor,idxB:torch.Tensor):
        super().__init__()
        self.rep = k
        self.device = device
        self.dtype = dtype
        self.rank = rank
        self.register_buffer("idxA", idxA.to(device).to(torch.long))
        self.register_buffer("idxB", idxB.to(device).to(torch.long))
        self.cutoff = cutoff
        self.register_buffer("pair_idx", torch.cartesian_prod(self.idxA,self.idxB))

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
