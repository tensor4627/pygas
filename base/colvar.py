import torch
from typing import Dict,Tuple,List
from ase.io import read
import numpy as np
from ase import data as ase_data
from ase.data import atomic_numbers
from torch import linalg as LA
import torch.nn.functional as F
import math

class CV(torch.nn.Module):
    def __init__(self):
        super().__init__()

class SwitchBaseCV(CV):
    def __init__(self,n_atoms, switch_func:torch.nn.Module):
        super().__init__()
        # self.register_buffer("n_atoms", torch.tensor(n_atoms, dtype=torch.long))
        self.n_atoms = n_atoms
        self.switch = switch_func
class CoordNum(SwitchBaseCV):
    def __init__(self,n_atoms,switch_func):
        super().__init__(n_atoms,switch_func)

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            n_atoms = dicts["Settings"]["n_atoms"],
            switch_func = dicts["CN"]["SwitchFunc"]
            )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return coordNum

    def forward(self,side_vector:torch.Tensor,side_array: torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = coordNum.scatter_add(0, side_array[:,0], switch)
        return coordNum
    
    def other_forward(self,side_vector:torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        switch = self.switch.forward(cdist)
        return switch

class Q4(SwitchBaseCV):
    def __init__(self,n_atoms,switch_func):
        super().__init__(n_atoms,switch_func)
        # 计算常量 a4
        pi = 3.14159265358979
        self.a44 = (3/16)*(35/pi/2)**(0.5)
        self.a43 = (-3/8)*(35/pi)**(0.5)
        self.a42 = (3/8)*(5/pi/2)**(0.5)
        self.a41 = (-3/8)*(5/pi)**(0.5)
        self.a40 = (3/16)*(1/pi)**(0.5)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms = dicts["Settings"]["n_atoms"],
                   switch_func = dicts["Q4"]["SwitchFunc"],
                   )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        cutoff_tensor = 1e-4*torch.ones((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = torch.where(coordNum>1e-4,coordNum,cutoff_tensor)
        return switch.detach(), coordNum.detach()

    def forward(self,pcvector:torch.Tensor,side_array: torch.Tensor):
        side_start = side_array[:,0]
        switch,cn = self._switch_func(pcvector,side_start)
        x = pcvector[:,0]
        y = pcvector[:,1]
        z = pcvector[:,2]
        pvec2 = torch.square(pcvector)
        x2 = pvec2[:,0]
        y2 = pvec2[:,1]
        z2 = pvec2[:,2]
        r2 = pvec2.sum(1)
        r4 = r2**2

        y44  = self.a44*torch.stack((((x2-y2)**2)-4*x2*y2,(4*x*y*(x2-y2))),1)
        y43  = self.a43*torch.stack((x*(x2-3*y2),y*(3*x2-y2)),1)*z.unsqueeze(1)
        y42  = self.a42*torch.stack(((x2-y2),(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y41  = self.a41*torch.stack((x,y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y40  = self.a40*torch.stack((35*(z2**2)-30*z2*r2+3*r4,0*z),1)
        y4p1 = -self.a41*torch.stack((x,-y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y4p2 = self.a42*torch.stack(((x2-y2),-(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y4p3 = -self.a43*torch.stack((x*(x2-3*y2),-y*(3*x2-y2)),1)*z.unsqueeze(1)
        y4p4 = self.a44*torch.stack((((x2-y2)**2)-4*x2*y2,-(4*x*y*(x2-y2))),1)

        y4 = torch.stack((y44,y43,y42,y41,y40,y4p1,y4p2,y4p3,y4p4),dim=0)/r4.reshape(1,-1,1)#(9,nn,2)
        switch = switch.unsqueeze(0).unsqueeze(-1)
        Y4 = switch*y4
        Y4_pa = torch.zeros((y4.shape[0],self.n_atoms,2),device = pcvector.device,dtype = pcvector.dtype)
        Y4_pa = Y4_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(9,-1,2),Y4).norm(2,-1) #(9,n)
        q4 = Y4_pa.norm(2,0)
        return q4/cn
    

class Q6(SwitchBaseCV):
    def __init__(self,n_atoms,switch_func):
        super().__init__(n_atoms,switch_func)
        # 计算常量 a4
        pi = 3.14159265358979
        a66 = (1/64)*(3003/pi)**(0.5)
        a65 = (-3/32)*(1001/pi)**(0.5)
        a64 = (3/32)*(91/pi/2)**(0.5)
        a63 = (-1/32)*(1365/pi)**(0.5)
        a62 = (1/64)*(1365/pi)**(0.5)
        a61 = (-1/16)*(273/pi/2)**(0.5)
        a60 = (1/32)*(13/pi)**(0.5)
        self.register_buffer("a6", torch.tensor([a66, a65, a64, a63, a62, a61, a60, -a61, a62,-a63,a64,-a65,a66]))
        self.register_buffer("conj", torch.tensor([1,-1]))

    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms = dicts["Settings"]["n_atoms"],
                   switch_func = dicts["Q6"]["SwitchFunc"]
                   )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)+1e-7
        coordNum = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return switch, coordNum

    def forward(self,pcvector:torch.Tensor,side_array: torch.Tensor):
        side_start = side_array[:,0]
        switch,cn = self._switch_func(pcvector,side_start)
        r = pcvector.norm(2,1,keepdim=True)
        fpcv = pcvector/r
        fpcv2 = fpcv**2
        fpcv4 = fpcv2**2
        x = fpcv[:,0]
        y = fpcv[:,1]
        z = fpcv[:,2]

        x2 = fpcv2[:,0]
        y2 = fpcv2[:,1]
        z2 = fpcv2[:,2]

        x4 = fpcv4[:,0]
        y4 = fpcv4[:,1]
        z4 = fpcv4[:,2]

        Sp0 = (231*z4*z2-315*z4+105*z2-5).unsqueeze(1)*torch.tensor([1,0],device=pcvector.device,dtype=pcvector.dtype).reshape(-1,2)
        Sp1 = (z*(33*z4-30*z2+5)).unsqueeze(1)*torch.stack((x,y),dim=1)
        Sp2 = ((33*z4-18*z2+1)).unsqueeze(1)*torch.stack(((x2-y2),(2*x*y)),1)
        Sp3 = (z*(11*z2-3)).unsqueeze(1)*torch.stack((x*(x2-3*y2),y*(3*x2-y2)),1)
        Sp4 = ((11*z2-1)).unsqueeze(1)*torch.stack((((x2-y2)**2)-4*x2*y2,(4*x*y*(x2-y2))),1)
        Sp5 = z.unsqueeze(1)*torch.stack((x*(x4-10*x2*y2+5*y4),y*(5*x4-10*x2*y2+y4)),1)
        Sp6 = torch.stack((x4*(x2-15*y2)+y4*(15*x2-y2),2*x*y*(3*x2-y2)*(x2-3*y2)),1)


        Sp6p = torch.stack((Sp6,Sp5,Sp4,Sp3,Sp2,Sp1),dim=0)
        Sp6n = torch.flip(self.conj.reshape(1,1,2)*Sp6p,dims=[0])
        Sp66 = torch.cat((Sp6p,Sp0.unsqueeze(0),Sp6n),0)
        switch = switch.unsqueeze(0).unsqueeze(-1)
        Y6 = switch*Sp66
        Y6_pa = torch.zeros((13,self.n_atoms,2),device=pcvector.device,dtype=pcvector.dtype)
        Y6_pa = Y6_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(13,-1,2),Y6)
        q6_2_pa = torch.square(self.a6.reshape(-1,1)*torch.norm(Y6_pa,dim=2))#(13,n)
        q6 = torch.norm(q6_2_pa,dim=0)#(n)
        Q6_ = q6/cn
        return Q6_
    
class Q6new(SwitchBaseCV):
    """
    Q6 Steinhardt order parameter matching PLUMED convention.

    Q6(i) = sqrt(4π/13 * Σ_{m=-6}^{6} |q6m(i)|²)
    q6m(i) = (1/cn(i)) * Σ_j w_ij * Y_{6m}(r̂_ij)

    Complex SH: each m stores [Re, Im]. Since Y_{6,-m} = (-1)^m·conj(Y_{6,m}),
    |q6m|² + |q6,-m|² = 2(Re²+Im²), giving weight-2 for m>0.
    """
    def __init__(self, n_atoms, switch_func):
        super().__init__(n_atoms, switch_func)
        pi = torch.pi
        a60 = (1/32)  * (13/pi)**0.5
        a61 = (-1/16) * (273/(2*pi))**0.5
        a62 = (1/64)  * (1365/pi)**0.5
        a63 = (-1/32) * (1365/pi)**0.5
        a64 = (3/32)  * (91/(2*pi))**0.5
        a65 = (-3/32) * (1001/pi)**0.5
        a66 = (1/64)  * (3003/pi)**0.5
        self.register_buffer("a6", torch.tensor([a60, a61, a62, a63, a64, a65, a66]))
        # m=0 counts once; m=1..6 each counts twice (m and -m pair)
        self.register_buffer("m_weight", torch.tensor([1., 2., 2., 2., 2., 2., 2.]))

    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms=dicts["Settings"]["n_atoms"],
                   switch_func=dicts["Q6"]["SwitchFunc"])

    def _qlm(self, pcvector: torch.Tensor, side_array: torch.Tensor):
        """
        Compute per-atom complex SH averages for l=6.

        Returns:
            qlm   : (7, n_atoms, 2)  [Re, Im] for m=0..6, prefactors included, cn-normalized
            cn    : (n_atoms,)
            sigma : (N_edges,)
        """
        side_start = side_array[:, 0]

        r = pcvector.norm(2, dim=1)
        sigma = self.switch(r)

        cn = torch.zeros(self.n_atoms, device=pcvector.device, dtype=pcvector.dtype)
        cn.scatter_add_(0, side_start, sigma)

        v = pcvector / r.clamp_min(1e-12).unsqueeze(1)
        x, y, z = v[:, 0], v[:, 1], v[:, 2]
        x2, y2, z2 = x*x, y*y, z*z
        x4, y4, z4 = x2*x2, y2*y2, z2*z2

        P1 = z*(33*z4 - 30*z2 + 5)
        P2 = 33*z4 - 18*z2 + 1
        P3 = z*(11*z2 - 3)
        P4 = 11*z2 - 1
        zeros = torch.zeros_like(x)

        # (7, N_edges, 2): [Re, Im] of the polynomial factor of Y_{6m}
        Y = torch.stack([
            torch.stack([231*z4*z2 - 315*z4 + 105*z2 - 5,  zeros],                       dim=1),  # m=0
            torch.stack([P1*x,                               P1*y],                      dim=1),  # m=1
            torch.stack([P2*(x2-y2),                         P2*(2*x*y)],                dim=1),  # m=2
            torch.stack([P3*(x*(x2-3*y2)),                   P3*(y*(3*x2-y2))],          dim=1),  # m=3
            torch.stack([P4*((x2-y2)**2-4*x2*y2),           P4*(4*x*y*(x2-y2))],         dim=1),  # m=4
            torch.stack([z*(x*(x4-10*x2*y2+5*y4)),          z*(y*(5*x4-10*x2*y2+y4))],   dim=1),  # m=5
            torch.stack([x4*(x2-15*y2)+y4*(15*x2-y2),       2*x*y*(3*x2-y2)*(x2-3*y2)],  dim=1),  # m=6
        ], dim=0)  # (7, N_edges, 2)

        Y = self.a6.reshape(7, 1, 1) * Y          # apply normalization prefactors
        Y = sigma.reshape(1, -1, 1) * Y            # apply switching function

        qlm = torch.zeros(7, self.n_atoms, 2, device=pcvector.device, dtype=pcvector.dtype)
        qlm.scatter_add_(1, side_start.reshape(1, -1, 1).expand(7, -1, 2), Y)
        qlm = qlm / cn.clamp_min(1e-12).reshape(1, -1, 1)

        return qlm, cn, sigma

    def forward(self, pcvector: torch.Tensor, side_array: torch.Tensor):
        """Per-atom Q6(i) = sqrt(4π/13 · Σ_{m=-6}^{6} |q6m(i)|²), PLUMED-compatible."""
        qlm, _, _ = self._qlm(pcvector, side_array)
        qlm2 = (qlm**2).sum(dim=2)  # (7, n_atoms): |q6m(i)|² = Re²+Im²
        Q6 = torch.sqrt((4*torch.pi/13) * (self.m_weight.reshape(-1, 1) * qlm2).sum(dim=0))
        return Q6

    def local_q6(self, pcvector: torch.Tensor, side_array: torch.Tensor):
        """
        Per-atom PLUMED-style local Q6:
        s6(i) = (1/cn(i)) · Σ_{j∈N(i)} w_ij · Σ_{m=-6}^{6} Re[u6m*(i) · u6m(j)]
        where u6m(i) = q6m(i) / ||q6(i)|| is the normalized q6 director.
        """
        qlm, cn, sigma = self._qlm(pcvector, side_array)
        qlm2 = (qlm**2).sum(dim=2)
        qlm_norm = torch.sqrt((self.m_weight.reshape(-1, 1) * qlm2).sum(dim=0))
        qlm = qlm / qlm_norm.clamp_min(1e-12).reshape(1, -1, 1)

        side_start = side_array[:, 0]
        side_end   = side_array[:, 1]

        qlm_i = qlm[:, side_start, :]                              # (7, N_edges, 2)
        qlm_j = qlm[:, side_end,   :]                              # (7, N_edges, 2)

        dot_m = (qlm_i * qlm_j).sum(dim=2)                         # (7, N_edges)
        dot   = (self.m_weight.reshape(-1, 1) * dot_m).sum(dim=0)  # (N_edges)

        s6 = torch.zeros(self.n_atoms, device=pcvector.device, dtype=pcvector.dtype)
        s6.scatter_add_(0, side_start, sigma * dot)
        s6 = s6 / cn.clamp_min(1e-12)
        return s6

    def global_q6(self, pcvector: torch.Tensor, side_array: torch.Tensor):
        """Global Q6: average q6m over all atoms, then apply PLUMED formula."""
        qlm, _, _ = self._qlm(pcvector, side_array)
        qlm_global  = qlm.mean(dim=1)                             # (7, 2)
        qlm2_global = (qlm_global**2).sum(dim=1)                  # (7,): |q6m_global|²
        Q6_global = torch.sqrt((4*torch.pi/13) * (self.m_weight * qlm2_global).sum())
        return Q6_global


class Q6vc(SwitchBaseCV):
    def __init__(self, n_atoms, switch_func):
        super().__init__(n_atoms,switch_func)
        pi = torch.pi

    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms = dicts["Settings"]["n_atoms"],
                   switch_func = dicts["Q6"]["SwitchFunc"]
                   )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)+1e-7
        coordNum = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return switch, coordNum
    
    @staticmethod
    def complex_multiply(a:torch.Tensor,b:torch.Tensor):
        a_r,a_i = a[:,:,0],a[:,:,1]
        b_r,b_i = b[:,:,0],b[:,:,1]
        c_r,c_i = a_r*b_r-a_i*b_i,a_r*b_i+b_r*a_i
        return c_r,c_i
    
    @staticmethod
    def cartesian_to_spherical(v: torch.Tensor):
        # v: (N,3)
        x, y, z = v.unbind(-1)

        r = torch.norm(v, dim=-1).clamp_min(1e-12)
        inv_r = 1.0 / r

        cos_theta = z * inv_r
        sin_theta = torch.sqrt((1.0 - cos_theta * cos_theta).clamp_min(0.0))

        phi = torch.atan2(y, x)

        return cos_theta, sin_theta, phi
    
    def sph_harm_l3(self,v: torch.Tensor):
        """
        v: (N,3)
        return: (N,7,2)  m=-3..3, [real, imag]
        """

        cos_t, sin_t, phi = self.cartesian_to_spherical(v)

        # ---- P_l^m ----
        P30 = 0.5 * (5*cos_t**3 - 3*cos_t)
        P31 = -1.5 * sin_t * (5*cos_t**2 - 1)
        P32 = 15.0 * cos_t * sin_t**2
        P33 = -15.0 * sin_t**3

        # ---- normalization（常数提前固化，避免 lgamma）----
        c0 = 0.7463526651802308   # K(3,0)
        c1 = 0.3231801841141506   # K(3,1)
        c2 = 1.0219854764332823   # K(3,2)
        c3 = 0.4172238236327841   # K(3,3)

        # ---- trig 复指数（一次性算完）----
        sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

        sin2 = 2*sin_phi*cos_phi
        cos2 = 2*cos_phi*cos_phi - 1

        sin3 = 3*sin_phi - 4*sin_phi**3
        cos3 = 4*cos_phi**3 - 3*cos_phi

        # ---- e^{imφ} ----
        E = torch.stack([
            torch.stack([cos3, -sin3], dim=-1),  # m=-3
            torch.stack([cos2, -sin2], dim=-1),  # m=-2
            torch.stack([cos_phi, -sin_phi], dim=-1),  # m=-1
            torch.stack([torch.ones_like(phi), torch.zeros_like(phi)], dim=-1),  # m=0
            torch.stack([cos_phi, sin_phi], dim=-1),   # m=1
            torch.stack([cos2, sin2], dim=-1),         # m=2
            torch.stack([cos3, sin3], dim=-1),         # m=3
        ], dim=1)  # (N,7,2)

        # ---- P & normalization 对齐 m ----
        P = torch.stack([P33, P32, P31, P30, P31, P32, P33], dim=1)
        C = torch.tensor([c3, c2, c1, c0, c1, c2, c3],
                        dtype=v.dtype, device=v.device).view(1,7,1)

        # ---- 合成 ----
        Y = P.unsqueeze(-1) * C * E

        # ---- 负m修正 (-1)^m 共轭 ----
        sign = torch.tensor([-1, 1, -1, 1, 1, 1, 1],
                            dtype=v.dtype, device=v.device).view(1,7,1)
        Y = Y * sign

        return Y

    def compute_q6m(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        Y6m = self.sph_harm_l3(pcvector)
        s,c = self._switch_func(pcvector,side_array[:,0])
        q6m = torch.zeros((self.n_atoms,7,2), device=pcvector.device, dtype=pcvector.dtype)
        q6m = q6m.scatter_add(0, side_array[:,0].view(-1, 1, 1).expand(-1, 7, 2), s.view(-1,1,1)*Y6m)
        q6m_cut = q6m / c.view(-1,1,1)
        return q6m_cut

    def comute_local_q6(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        conj = torch.tensor([1,-1],dtype = pcvector.dtype,device = pcvector.device).reshape(1,1,2)
        s,c = self._switch_func(pcvector,side_array[:,0])
        q6m = self.compute_q6m(pcvector,side_array)
        q6_start = q6m[side_array[:,0],:,:] * conj
        q6_end   = q6m[side_array[:,1],:,:]
        total_re,total_im = self.complex_multiply(q6_start,q6_end)
        lq6m = torch.zeros((self.n_atoms,7), device=pcvector.device, dtype=pcvector.dtype)
        lq6m = lq6m.scatter_add(0, side_array[:,0].view(-1, 1).expand(-1, 7),s.view(-1,1)*total_re)
        lq6 = torch.sum(lq6m,dim = 1)
        return lq6/c

class Volume(torch.nn.Module):
    def __init__(self,scale:float=1):
        super().__init__()  
        self.scale = scale

    @classmethod
    def from_dict(cls, dicts):
        return cls(scale = dicts["Volume"]["div_factor"])

    def forward(self,cell)->torch.Tensor:
        return torch.linalg.det(cell)/self.scale
    
class CellParam6d(torch.nn.Module):
    def __init__(self,scale:float=1):
        super().__init__()
        self.scale = scale
        self.register_buffer("triu_index", torch.tensor([0,4,8,1,2,5],dtype=torch.long))

    @classmethod
    def from_dict(cls, dicts):
        return cls(scale = dicts["CellParam6d"]["div_factor"])
    
    def forward(self,cell)->torch.Tensor:
        return self.trans33to6(cell)/self.scale

    def trans33to6(self,cell:torch.Tensor)->torch.Tensor:
        symcell = 0.5*(cell+cell.T)
        h_param = symcell.flatten()[self.triu_index]
        return h_param

class Tetrahedral(torch.nn.Module):
    def __init__(self,n_atoms,cutoff:float):
        super().__init__()
        self.register_buffer("n_atoms", torch.tensor(n_atoms, dtype=torch.long))
        self.cutoff = cutoff

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            n_atoms = dicts["Settings"]["n_atoms"],
            cutoff = dicts["Tetrahedral"]["cutoff"]
            )
    
    def compute_pairwise_angles_vectorized(self,T: torch.Tensor, index: torch.Tensor,eps:float=1e-1):
        """
        完全并行化的方法，对每个组内的向量两两计算夹角，并返回所有夹角及其对应的组索引。

        参数:
            T (torch.Tensor): 形状为 (M, 3) 的张量，表示 M 个三维向量。
            index (torch.Tensor): 形状为 (M,) 的一维索引张量，值在 0~N-1 之间。
            
        返回:
            angles (torch.Tensor): 形状为 (P,) 的张量，包含所有计算得到的夹角（以弧度表示）。
            angle_indices (torch.Tensor): 形状为 (P,) 的张量，表示每个夹角对应的组索引。
        """
        # 1. 获取唯一的组索引及每组的数量
        unique_indices, counts = torch.unique(index, sorted=True, return_counts=True)
        N = unique_indices.size(0)  # 组数量
        K = counts.max().item()     # 最大组大小

        # 2. 按索引排序，以便相同组的向量在一起
        sorted_order = torch.argsort(index)
        sorted_T = T[sorted_order]  # (M, 3)

        # 3. 计算每个组的起始偏移量
        group_offsets = torch.cat([torch.tensor([0], device=counts.device), counts.cumsum(0)[:-1]])  # (N,)

        # 4. 创建填充后的张量和掩码
        padded_T = torch.zeros(*(N, K, 3), device=T.device, dtype=T.dtype)  # (N, K, 3)
        mask = torch.arange(K, device=counts.device).unsqueeze(0) < counts.unsqueeze(1)  # (N, K)

        # 5. 将排序后的向量填充到 padded_T 中
        # 生成每个组内的向量索引
        indices = group_offsets.unsqueeze(1) + torch.arange(K, device=T.device).unsqueeze(0)  # (N, K)
        indices = indices.clamp(max=sorted_T.size(0) - 1)  # 防止越界
        selected_T = sorted_T[indices]  # (N, K, 3)
        padded_T[mask] = selected_T[mask]

        # 6. 计算两两夹角
        # 6.1 扩展维度以便广播
        vec1 = padded_T.unsqueeze(2)  # (N, K, 1, 3)
        vec2 = padded_T.unsqueeze(1)  # (N, 1, K, 3)

        # 6.2 计算点积
        dot = (vec1 * vec2).sum(-1)  # (N, K, K)

        # 6.3 计算范数
        norm1 = vec1.norm(2,-1)     # (N, K, 1)
        norm2 = vec2.norm(2,-1)     # (N, 1, K)
        norm_product = (norm1 * norm2).clamp(min=1e-8)  # (N, K, K)

        # 6.4 计算余弦相似度并限制范围
        cos_theta = (dot / norm_product).clamp(-1.0, 1.0)  # (N, K, K)

        # 6.5 计算夹角（弧度）
        # angles = torch.acos(cos_theta)  # (N, K, K)

        # 7. 创建上三角掩码（不包括对角线）
        triu_mask = torch.triu(torch.ones_like(cos_theta, dtype=torch.bool), diagonal=1)  # (N, K, K)

        # 8. 创建有效对的掩码（排除填充部分）
        mask_pair = mask.unsqueeze(1) & mask.unsqueeze(2)  # (N, K, K)

        # 9. 最终掩码：仅保留上三角且为有效对
        final_mask = triu_mask & mask_pair  # (N, K, K)

        # 10. 提取有效的夹角
        # valid_angles = angles[final_mask]  # (P,)
        valid_angles = cos_theta[final_mask]  # (P,)

        # 11. 生成对应的组索引
        angles_per_group = (counts * (counts - 1)) // 2  # (N,)
        angle_indices = unique_indices.repeat_interleave(angles_per_group)  # (P,)
        mask = valid_angles<(1-eps)
        valid_angles = valid_angles[mask]
        angle_indices = angle_indices[mask]

        return valid_angles, angle_indices

    def forward(self,side_vector:torch.Tensor,side_array: torch.Tensor):
        cdist = side_vector.norm(2,1)
        cutoff_mask = cdist<self.cutoff
        c_sv = side_vector[cutoff_mask]
        c_sa = side_array[cutoff_mask]
        cos_theta,angle_array = self.compute_pairwise_angles_vectorized(c_sv,c_sa[:,0])
        temp = (cos_theta+1/3)**2
        q = torch.zeros((self.n_atoms,), device=side_vector.device, dtype=side_vector.dtype)
        q = q.scatter_add(0, angle_array, temp)
        q = 1-3/8*q
        return q
    
class EnvSim(torch.nn.Module):
    def __init__(self,sigma:float=0.2,lambda_:float = 100, ref_path="EnvSimReferences.xyz",atoms_path="model.xyz",type_weight:float=0) -> None:
        super(EnvSim, self).__init__()
        ref_env = read(ref_path,":")
        model_atoms = read(atoms_path)
        # self.ref_env =ref_env
        neighbor_atoms = np.array([_atoms.numbers for _atoms in ref_env]).flatten()
        # center_atoms = np.array([atomic_numbers[list(atoms.arrays["center"])] for atoms in ref_env])
        temp_list = []
        for _atoms in ref_env:
            center_list = list(_atoms.arrays["center"])
            center_number_list = [atomic_numbers[key] for key in center_list]
            temp_list.extend(center_number_list)
        center_atoms = np.array(temp_list)
        self.register_buffer("typewise_vector", torch.from_numpy(np.stack((neighbor_atoms,center_atoms),axis=1)))
        self.register_buffer("atoms_numbers", torch.from_numpy(model_atoms.numbers))
        self.register_buffer("n_atoms", torch.tensor(len(model_atoms.numbers), dtype=torch.long))
        self.type_weight = type_weight

        seg_nums = np.array([len(_atoms.numbers) for _atoms in ref_env])
        self.register_buffer("seg_nums", torch.from_numpy(seg_nums))
        self.sigma = sigma
        self.lambda_ = lambda_
        self.register_buffer("all_pos", torch.from_numpy(np.concatenate([_atoms.positions for _atoms in ref_env],axis=0)))
        seg_points = np.cumsum(seg_nums)
        self.register_buffer("seg_points", torch.from_numpy(np.insert(seg_points,0,0)).to(torch.long))
        self.register_buffer("cutoff", torch.tensor(torch.norm(self.all_pos,dim=1).max()+3*sigma))

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            sigma = dicts["EnvSim"]["sigma"],
            lambda_ = dicts["EnvSim"]["lambda"],
            ref_path = dicts["EnvSim"]["ref_path"],
            atoms_path = dicts["EnvSim"]["atom_path"],
            type_weight = dicts["EnvSim"]["type_weight"]
            )

    def pairwise_distance(self,x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        deltav = x1.unsqueeze(1) - x2.unsqueeze(0)
        dis2 = torch.sum(deltav ** 2, dim=2)
        return dis2

    def forward(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        distance = pcvector.norm(2,1)
        cutoff_mask = distance<self.cutoff
        temp_vec = -pcvector[cutoff_mask] #反向
        cutoff_side_array = side_array[cutoff_mask]
        neighbor_typewise = self.atoms_numbers[cutoff_side_array]
        dis2 = self.pairwise_distance(temp_vec,self.all_pos)
        type_dis2 = self.pairwise_distance(neighbor_typewise,self.typewise_vector)
        output =torch.zeros((self.n_atoms,self.seg_nums.shape[0]),dtype=pcvector.dtype,device=pcvector.device)
        rho_matrix = torch.exp(-(dis2+self.type_weight*type_dis2)/(4*self.sigma*self.sigma))
        # rho_matrix = torch.exp(-(dis2+type_dis2)/(4*self.sigma*self.sigma))
        rho_each = torch.vstack([torch.sum(rho_matrix[:,self.seg_points[i]:self.seg_points[i+1]],1) for i in range(len(self.seg_nums))]).transpose(1,0)
        output = output.scatter_add(0,cutoff_side_array[:,0].unsqueeze(-1).expand(-1,rho_each.shape[1]),rho_each)
        output = (1/self.lambda_)*torch.log(torch.sum(torch.exp(self.lambda_*output/self.seg_nums.reshape(1,-1)),-1))
        return output
    

class GeoCenter(torch.nn.Module):
    def __init__(self,idx:torch.Tensor):
        super().__init__()

        self.register_buffer("idx", idx.to(torch.long))
        up_temp = self.idx[0]*torch.ones_like(self.idx,device=self.idx.device,dtype=self.idx.dtype)
        self.register_buffer("pair_idx", torch.hstack((up_temp.reshape(-1,1),self.idx.reshape(-1,1))))
        

    def forward(self,pcvector:torch.Tensor,side_array:torch.Tensor,pos:torch.Tensor,cell:torch.Tensor):
        d_cell = cell.detach()
        pos0 = pos[self.idx[0]]
        select_rows = pcvector[self._find_where_have_B_in_A(side_array,self.pair_idx),:] #self-vector neglect because there's no bond to oneself 
        # geo_center_pos = pos0+torch.mean(select_rows,dim=0)
        geo_center_pos = pos0+torch.sum(select_rows,dim=0)/(select_rows.shape[0]+1)
        return self._return_to_pri_cell(geo_center_pos,d_cell)

    @staticmethod
    def _return_to_pri_cell(positions:torch.Tensor,cell:torch.Tensor)->torch.Tensor:
        inv_cell = torch.inverse(cell)

        # 将笛卡尔坐标转换为晶格坐标
        fractional = positions @ inv_cell.T

        # 应用周期性边界条件，将坐标限制在 [0,1) 范围内
        fractional = fractional - torch.floor(fractional)

        # 将晶格坐标转换回笛卡尔坐标
        wrapped = fractional @ cell.T

        return wrapped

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
    
class GroupVector(torch.nn.Module):
    def __init__(self,idxA:torch.Tensor,idxB:torch.Tensor):
        super().__init__()
        self.register_buffer("idxA", idxA.to(torch.long).reshape(-1))
        self.register_buffer("idxB", idxB.to(torch.long).reshape(-1))
        # 使用 meshgrid 生成组合
        A_expanded = self.idxA[:, None].expand(-1, self.idxB.shape[0])  # shape (n, m)
        B_expanded = self.idxB[None, :].expand(self.idxA.shape[0], -1)  # shape (n, m)

        # 组合成 (n*m, 2)
        up_idx = torch.stack([A_expanded.reshape(-1), B_expanded.reshape(-1)], dim=1)
        down_idx=torch.stack([B_expanded.reshape(-1), A_expanded.reshape(-1)], dim=1)
        # 拼接成形状 (2n*m, 2)
        self.register_buffer("pair_idx", torch.vstack((up_idx,down_idx)))

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            idxA = dicts["GroupVector"]["idxA"],
            idxB = dicts["GroupVector"]["idxB"],
            )

    @staticmethod
    def _find_where_have_B_in_A(A:torch.Tensor,B:torch.Tensor):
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
        select_indices = self._find_where_have_B_in_A(side_array,self.pair_idx)
        select_rows = pcvector[select_indices,:]
        return select_rows,select_indices
    
    @staticmethod
    def compute(pcvector:torch.Tensor,side_array:torch.Tensor,idxA:torch.Tensor,idxB:torch.Tensor):
        # 使用 meshgrid 生成组合
        A_expanded = idxA[:, None].expand(-1, idxB.shape[0])  # shape (n, m)
        B_expanded = idxB[None, :].expand(idxA.shape[0], -1)  # shape (n, m)

        # 组合成 (n*m, 2)
        up_idx = torch.stack([A_expanded.reshape(-1), B_expanded.reshape(-1)], dim=1)
        down_idx=torch.stack([B_expanded.reshape(-1), A_expanded.reshape(-1)], dim=1)
        pair_idx = torch.vstack((up_idx,down_idx))


        # 扩展维度使得可以广播
        A_expanded = side_array.unsqueeze(1)  # (N,1,2)
        B_expanded = pair_idx.unsqueeze(0)  # (1,M,2)

        # 比较所有二元组（自动广播），得到 (N,M) 布尔矩阵
        matches = (A_expanded == B_expanded).all(dim=2)  # (N,M)，每个元素是True或False

        # 对每一行判断是否有匹配（True）
        exists_in_B = matches.any(dim=1)  # (N,)

        # 找出存在的A的索引
        # matching_indices = exists_in_B.nonzero(as_tuple=False).squeeze(1)
        matching_indices = exists_in_B.nonzero()[:, 0]

        select_rows = pcvector[matching_indices,:]
        return select_rows,matching_indices
        
        
class ZoneSelect(torch.nn.Module):
    def __init__(self,lb:torch.Tensor,ub:torch.Tensor):
        super().__init__()
        self.register_buffer("lb", lb)
        self.register_buffer("ub", ub)

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            lb = dicts["ZoneSelect"]["lb"],
            ub = dicts["ZoneSelect"]["ub"],
            )

    def forward(self,pos:torch.Tensor):
        # 条件判断
        mask = ((pos >= self.lb) & (pos <= self.ub)).all(dim=1)

        # 获取满足条件的索引
        matching_indices = mask.nonzero()[:, 0]
        match_pos = pos[mask]
        return match_pos,matching_indices
    
class Torsion(torch.nn.Module):
    def __init__(self,idx:torch.Tensor,device=torch.device("cuda"),dtype=torch.double):
        super().__init__()
        self.register_buffer("idx", idx.to(torch.int))
        self.register_buffer("pair_idx", torch.tensor([[idx[0],idx[1]],
                                                      [idx[1],idx[2]],
                                                      [idx[2],idx[3]]]).to(torch.int))

    def torsion(self,Vectors):
        A = Vectors[0,:]
        B = Vectors[1,:]
        C = Vectors[2,:]
        D = Vectors[3,:]
        """
        计算由四个点 A、B、C、D 定义的两个平面（ABC 和 BCD）之间的二面角。
        参数:
            A, B, C, D: torch.Tensor，形状为 (3,) 的张量，表示三维空间中的点坐标。
        返回:
            angle_deg: float，二面角的度数，范围为 [-180, 180]。
        """
        # 计算向量
        AB = B - A
        BC = C - B
        CD = D - C

        # 计算法向量
        n1 = torch.cross(AB, BC)
        n2 = torch.cross(BC, CD)

        # 归一化法向量
        n1_norm = n1 / torch.norm(n1)
        n2_norm = n2 / torch.norm(n2)
        bc_norm = BC / torch.norm(BC)

        # 计算角度的余弦和正弦
        cos_angle = torch.dot(n1_norm, n2_norm)
        sin_angle = torch.dot(torch.cross(n1_norm, n2_norm), bc_norm)

        # 使用 atan2 计算角度，范围为 [-π, π]
        angle_rad = torch.atan2(sin_angle, cos_angle)

        # 转换为度数
        # angle_deg = angle_rad * 180.0 / math.pi

        return angle_rad
    
    @staticmethod
    def _find_where_have_B_in_A(A:torch.Tensor,B:torch.Tensor):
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
    
    def simple_forward(self,pos:torch.Tensor):
        Vectors = pos[self.idx]
        return self.torsion(Vectors)

    @staticmethod
    def _return_to_pri_cell(positions:torch.Tensor,cell:torch.Tensor)->torch.Tensor:
        inv_cell = torch.inverse(cell)

        # 将笛卡尔坐标转换为晶格坐标
        fractional = positions @ inv_cell.T

        # 应用周期性边界条件，将坐标限制在 [0,1) 范围内
        fractional = fractional - torch.floor(fractional)

        # 将晶格坐标转换回笛卡尔坐标
        wrapped = fractional @ cell.T

        return wrapped

    def forward(self,pos:torch.Tensor,cell:torch.Tensor):
        Vectors = self._return_to_pri_cell(pos[self.idx],cell.detach())
        return self.torsion(Vectors)
    
class PairwiseDistanceMean(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    @staticmethod
    def minimum_image_distance_matrix(positions:torch.Tensor, H:torch.Tensor):
        """
        Compute pairwise distances under periodic boundary conditions.
        
        positions: (N, 3) tensor of Cartesian coordinates
        H: (3, 3) lattice matrix, columns are lattice vectors
        """
        N = positions.shape[0]

        # Inverse lattice matrix: from Cartesian to fractional coords
        H_inv = torch.linalg.inv(H)

        # Convert to fractional coordinates
        frac = (positions @ H_inv.T)  # (N, 3)

        # Compute all pairwise differences in fractional space
        delta_frac = frac[:, None, :] - frac[None, :, :]  # (N, N, 3)

        # Apply minimum image convention
        delta_frac -= torch.round(delta_frac)

        # Convert back to Cartesian
        delta_cart = delta_frac @ H.T  # (N, N, 3)

        # Compute pairwise distances
        dist_matrix = torch.norm(delta_cart, dim=-1)  # (N, N)

        # Remove self-distances by masking diagonal
        mask = ~torch.eye(N, dtype=torch.bool)
        pairwise_distances = dist_matrix[mask]

        # Average over all unique pairs
        avg_pairwise_distance = pairwise_distances.mean()

        return avg_pairwise_distance
    
    @staticmethod
    def mean_nearest_neighbor_distance(positions:torch.Tensor, H:torch.Tensor):
        """
        Compute mean nearest-neighbor distance with periodic boundary conditions.

        positions: (N, 3) tensor of Cartesian coordinates
        H: (3, 3) lattice matrix, columns are lattice vectors
        """
        N = positions.shape[0]
        H_inv = torch.linalg.inv(H)
        frac = positions @ H_inv.T  # (N, 3)

        delta_frac = frac[:, None, :] - frac[None, :, :]  # (N, N, 3)
        delta_frac -= torch.round(delta_frac)  # apply minimum image convention

        delta_cart = delta_frac @ H.T  # convert back to Cartesian
        dist_matrix = torch.norm(delta_cart, dim=-1)  # (N, N)

        # Mask out self-distance
        mask = torch.ones((N, N), dtype=torch.bool,device=torch.device("cuda"))
        mask.fill_diagonal_(False)
        dist_matrix_masked = dist_matrix.masked_fill(~mask, float('inf'))

        # Get min distance for each point
        nearest_distances = dist_matrix_masked.min(dim=1).values
        return nearest_distances.mean()
    
    def forward(self,pos,cell):
        return self.mean_nearest_neighbor_distance(pos,cell)
    
class IdxSelection(torch.nn.Module):
    def __init__(self,idx):
        super().__init__()
        self.register_buffer("idx", idx)
        self.register_buffer("pair_idx", self._pairwise_ordered(self.idx))

    @staticmethod
    def _pairwise_ordered(x: torch.Tensor) -> torch.Tensor:
        """
        生成输入一维张量 x 的所有有序两两配对（不包含自身与自身的配对）。
        
        参数:
            x (torch.Tensor): 形状为 (n,) 的一维张量。
            
        返回:
            torch.Tensor: 形状为 (n*(n-1), 2) 的张量，包含所有 (x[i], x[j]) 且 i != j。
        """
        # 确保输入为一维张量
        if x.dim() != 1:
            raise ValueError("输入张量必须是一维的")
        
        n = x.size(0)
        # 构造 i,j 索引矩阵
        i = torch.arange(n).unsqueeze(1).expand(n, n)   # shape [n, n]
        j = torch.arange(n).unsqueeze(0).expand(n, n)   # shape [n, n]
        
        # 只保留 i != j
        mask = i != j
        idx_i = i[mask]
        idx_j = j[mask]
        
        # 根据索引取值并拼成对
        return torch.stack([x[idx_i], x[idx_j]], dim=1)

    @staticmethod
    def _find_where_have_B_in_A(A:torch.Tensor,B:torch.Tensor):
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
    
    def filter_pair_distance(self,pcvector:torch.Tensor,side_array:torch.Tensor):
        filter_idx = self._find_where_have_B_in_A(side_array,self.pair_idx)
        select_pcv = pcvector[filter_idx,:] #self-vector neglect because there's no bond to oneself
        filter_sda = side_array[filter_idx,:]
        return select_pcv,filter_sda


class PeriodicTorsion(torch.nn.Module):
    """
    Torsion angle A-B-C-D with periodic boundary conditions.
    • Single frame, no batching
    • Always uses lattice (3 × 3)
    • No conditional branches
    """
    def __init__(self, atom_idx):
        super().__init__()
        self.register_buffer("atom_idx", torch.as_tensor(atom_idx, dtype=torch.long))

    @staticmethod
    def _mic(d_frac: torch.Tensor) -> torch.Tensor:               # minimum-image
        return d_frac - torch.round(d_frac)

    def forward(self, coords: torch.Tensor, lattice: torch.Tensor) -> torch.Tensor:
        inv_lat   = LA.inv(lattice)                               # (3,3)
        frac      = coords @ inv_lat.T                            # (N,3)
        f         = frac[self.atom_idx]                           # (4,3): A,B,C,D
        df        = f[1:] - f[:-1]                                # AB, BC, CD
        df_mic    = self._mic(df)                                 # (3,3)
        b         = df_mic @ lattice.T                            # (3,3) bond vecs

        n1        = torch.cross(b[0], b[1])                       # (3,)
        n2        = torch.cross(b[1], b[2])
        n1        = n1 / (LA.norm(n1) + 1e-12)
        n2        = n2 / (LA.norm(n2) + 1e-12)
        b2u       = b[1] / (LA.norm(b[1]) + 1e-12)
        m1        = torch.cross(n1, b2u)

        cos_t     = (n1 * n2).sum()
        sin_t     = (m1 * n2).sum()
        return -torch.atan2(sin_t, cos_t)                          # (-π, π] add an minus
    

class PairEntropy(torch.nn.Module):
    # by Pablo M. Piaggi etal. PRL 119, 015701 (2017) 
    def __init__(self, n_atoms,sigma,r_ic,r_oc,dx,kb=8.617343E-5):
        super().__init__()
        self.register_buffer("n_atoms", torch.tensor(n_atoms,dtype=torch.long))
        self.register_buffer("sigma", torch.tensor(sigma))
        self.register_buffer("r_ic", torch.tensor(r_ic))
        self.register_buffer("r_oc", torch.tensor(r_oc))
        self.register_buffer("dx", torch.tensor(dx))
        self.register_buffer("kb", torch.tensor(kb)) #eV/K

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            sigma = dicts["PairEntropy"]["sigma"],
            r_ic = dicts["PairEntropy"]["r_ic"],
            r_oc = dicts["PairEntropy"]["r_oc"],
            dx = dicts["PairEntropy"]["dx"],
            n_atoms =dicts["Settings"]["n_atoms"],
            kb = dicts["PairEntropy"]["kb"] if "kb" in dicts["PairEntropy"] else 8.617343E-5
            )

    def _density(self,volume):
        return self.n_atoms/volume

    def _distribution(self,pair_distance:torch.Tensor,r_tensor:torch.Tensor,volume):
        #r_tensor (M,)->(M,1)
        #pair_distance(NN,)->(1,NN)
        in_exp = (r_tensor.unsqueeze(-1)-pair_distance.unsqueeze(0))**2#(M,NN)
        part1 = 1./(4*torch.pi*self.n_atoms*self._density(volume)*(r_tensor**2))
        part2 = (1./(2*torch.pi*self.sigma*self.sigma)**(1/2))
        part3 = torch.sum(torch.exp(-(in_exp)/(2*self.sigma*self.sigma)),dim=1)
        # gr_tensor = 1./(4*torch.pi*self.n_atoms*self._density(volume)*r_tensor)*(1./(2*torch.pi*self.sigma)**(1/2))*torch.sum(torch.exp(-(in_exp)/(2*self.sigma*self.sigma)))
        gr_tensor = part1*part2*part3
        return gr_tensor
    
    def _volume(self,cell):
        return torch.linalg.det(cell)

    def _s2(self,r_tensor:torch.Tensor,pair_distance:torch.Tensor,volume):
        distri = self._distribution(r_tensor=r_tensor,pair_distance=pair_distance,volume=volume)+1e-12
        in_integral = (r_tensor**2)*(distri*(torch.log(distri)-1)+1)
        integral = -2*torch.pi*self._density(volume)*self.kb*torch.trapezoid(in_integral,r_tensor)
        return integral
    
    def forward(self,pcvector:torch.Tensor,cell:torch.Tensor):
        pcdist = pcvector.norm(2,1)
        step_num = int((self.r_oc-self.r_ic)/self.dx)
        r_tensor = torch.linspace(self.r_ic,self.r_oc,step_num,device=pcvector.device,dtype=pcvector.dtype)
        s2 = self._s2(r_tensor,pcdist,self._volume(cell))
        return s2

class Wasserstein1D(torch.nn.Module):
    def __init__(self,bins,sigma,temp,bf,wt,cv_start,cv_end,kde_sigma):
        super().__init__()
        self.bins = bins
        self.sigma2 = (sigma*sigma)
        self.temper = temp
        self.bias_factor = bf
        self.weight = wt
        self.cv_start = cv_start
        self.cv_end = cv_end
        self.kb =  8.617343E-5 #eV/K
        self.dx = (cv_end-cv_start)/bins
        self.kde_sigma = kde_sigma

    @classmethod
    def from_dict(cls, dicts):
        if "kde_simga" in dicts["EMD"]:
            return cls(
                bins = dicts["EMD"]["bins"],
                cv_start = dicts["EMD"]["cv_start"],
                cv_end = dicts["EMD"]["cv_end"],
                bf = dicts["EMD"]["bias_factor"],
                sigma =dicts["EMD"]["sigma"],
                wt =dicts["EMD"]["weight"],
                temp = dicts["EMD"]["temp"],
                kde_sigma = dicts["EMD"]["kde_sigma"]
                )
        else:
            return cls(
                bins = dicts["EMD"]["bins"],
                cv_start = dicts["EMD"]["cv_start"],
                cv_end = dicts["EMD"]["cv_end"],
                bf = dicts["EMD"]["bias_factor"],
                sigma =dicts["EMD"]["sigma"],
                wt =dicts["EMD"]["weight"],
                temp = dicts["EMD"]["temp"],
                kde_sigma= dicts["EMD"]["sigma"],
                device = dicts["Settings"]["device"],
                dtype = dicts["Settings"]["dtype"]
                )
            

    def calculate_hist_cv(self,cv_pa:torch.Tensor):
        histgram = self.kde(cv_pa)
        return histgram
    
    def soft_hist_linear(self,cv_pa:torch.Tensor):
        # xmin, xmax = x.min(), x.max()
        edges = torch.linspace(self.cv_start, self.cv_end, self.bins+1, device=cv_pa.device)
        centers = (edges[:-1] + edges[1:]) / 2
        width = edges[1] - edges[0]

        diff = (cv_pa[:, None] - centers[None, :]).abs()
        weights = torch.clamp(1 - diff / width, min=0)
        return weights.sum(0)
    
    def kde(self,x:torch.Tensor):
        grid = torch.linspace(self.cv_start, self.cv_end, self.bins, device=x.device)
        diff = x[:, None] - grid[None, :]
        return torch.exp(-diff**2/(2*self.kde_sigma**2)).mean(0)


    def _wasserstein_1d_batch(self,p:torch.Tensor,Q:torch.Tensor):
        diff = p.view(1,-1) - Q                   # (B,n)
        cumsum = torch.cumsum(diff, dim=-1)  # (B,n)
        W = torch.sum(torch.abs(cumsum), dim=-1)  # (B,)
        return W*self.dx
    
    def calculate_bias(self,hist_cv:torch.Tensor,hist_traj:torch.Tensor,bias_traj:torch.Tensor):
        distance = self._wasserstein_1d_batch(p=hist_cv,Q=hist_traj)
        gaussians = distance**2/(2*self.sigma2)
        ord_biases = self.weight*(torch.exp(-gaussians))
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()


class NEPDescriptor3b(torch.nn.Module):
    """
    平衡版 NEP descriptor
    - 多元素
    - GPU 友好
    - 内存受控
    - 可反向传播
    """

    def __init__(
        self,
        cutoff: float=5,
        n_radial: int=8,
        n_ang_radial: int=6,
        n_ang_l: int=4,
        # n_types: int=4,
        atomic_types:torch.Tensor=None,
        dtype=torch.float,
    ):
        super().__init__()

        self.cutoff = cutoff
        self.n_radial = n_radial
        self.n_ang_radial = n_ang_radial
        self.n_ang_l = n_ang_l


        unique_types = torch.unique(atomic_types)
        type_to_index = {int(t): i for i, t in enumerate(unique_types.tolist())}
        mapped = torch.tensor(
            [type_to_index[int(t)] for t in atomic_types],
            device=atomic_types.device,
            dtype=torch.long,
        )
        self.register_buffer("atomic_types", mapped)
        self.n_types = len(unique_types)
        self.dtype = dtype

        # ---- 元素对映射 ----
        # pair_map = {}
        # idx = 0
        # for a in range(self.n_types):
        #     for b in range(a, self.n_types):
        #         pair_map[(a, b)] = idx
        #         idx += 1

        # self.pair_map = pair_map
        # self.n_pairs = idx
        pair_id = torch.full(
            (self.n_types, self.n_types),
            -1,
            dtype=torch.long,
            device=mapped.device,
        )

        idx = 0
        for a in range(self.n_types):
            for b in range(a, self.n_types):
                pair_id[a, b] = idx
                pair_id[b, a] = idx
                idx += 1

        self.register_buffer("pair_id", pair_id)
        self.n_pairs = idx
    # ------------------------------------------------
    # cutoff
    # ------------------------------------------------
    def cutoff_fn(self, r:torch.Tensor) -> torch.Tensor:
        x = r / self.cutoff
        fc = 0.5 * (torch.cos(torch.pi * x) + 1.0)
        return fc * (r <= self.cutoff)

    # ------------------------------------------------
    # Chebyshev
    # ------------------------------------------------
    def chebyshev(self, x:torch.Tensor, n:int) -> torch.Tensor:
        T = [torch.ones_like(x), x]
        for k in range(2, n):
            T.append(2 * x * T[k - 1] - T[k - 2])
        return torch.stack(T[:n], dim=-1)

    # ------------------------------------------------
    # Legendre
    # ------------------------------------------------
    def legendre(self, x:torch.Tensor, l:int) -> torch.Tensor:
        P = [torch.ones_like(x)]
        if l > 1:
            P.append(x)
        for k in range(2, l):
            P.append(((2 * k - 1) * x * P[k - 1] - (k - 1) * P[k - 2]) / k)
        return torch.stack(P[:l], dim=-1)

    # ------------------------------------------------
    # forward
    # ------------------------------------------------
    def forward(self, pos:torch.Tensor, cell:torch.Tensor, edge_index:torch.Tensor):
        device = pos.device
        types = self.atomic_types
        if types.device != device:
            types = types.to(device)
        pair_id_map = self.pair_id
        if pair_id_map.device != device:
            pair_id_map = pair_id_map.to(device)
        if edge_index.device != device:
            edge_index = edge_index.to(device)
        N = pos.shape[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]

        # -----------------------
        # 边级别计算
        # -----------------------
        # rij_vec = pos[dst] - pos[src]
        rij_vec = self.mic_displacement(pos, cell, edge_index=edge_index)
        rij = torch.norm(rij_vec, dim=1)

        fc = self.cutoff_fn(rij)

        r_scaled_radial = 2.0 * rij / self.cutoff - 1.0

        # 二体 Chebyshev
        T_radial = self.chebyshev(r_scaled_radial, self.n_radial)
        G2_edge = fc.unsqueeze(-1) * T_radial

        # 三体 Chebyshev（单独阶数）
        T_ang = self.chebyshev(r_scaled_radial, self.n_ang_radial)

        # ------------------------------------------------
        # 二体（完全正确 & 高效版本）
        # ------------------------------------------------

        G2 = torch.zeros(
            N,
            self.n_radial,
            self.n_types,
            dtype=self.dtype,
            device=device
        )

        # 邻居类型
        neigh_type = types[dst]   # (M,)

        # 构造 one-hot
        type_onehot = torch.nn.functional.one_hot(
            neigh_type,
            num_classes=self.n_types
        ).to(self.dtype)   # (M, T)

        # 扩展维度
        # G2_edge: (M, R)
        # → (M, R, T)
        G2_edge_expanded = G2_edge.unsqueeze(-1) * type_onehot.unsqueeze(1)

        # index_add
        G2.index_add_(0, src, G2_edge_expanded)

        # reshape
        G2 = G2.reshape(N, -1)

        # ------------------------------------------------
        # 三体（内存平衡方案）
        # ------------------------------------------------

        # 按中心排序
        order = torch.argsort(src)
        src = src[order]
        dst = dst[order]
        rij_vec = rij_vec[order]
        rij = rij[order]
        fc = fc[order]
        T_ang = T_ang[order]

        counts = torch.bincount(src, minlength=N)
        offsets = torch.cumsum(counts, dim=0)
        offsets = torch.cat(
            [torch.tensor([0], device=device), offsets[:-1]]
        )

        G3 = torch.zeros(
            N,
            self.n_ang_radial,
            self.n_ang_l,
            self.n_pairs,
            dtype=self.dtype,
            device=device
        )

        # centers = torch.nonzero(counts >= 2, as_tuple=False).flatten()
        centers = torch.nonzero(counts >= 2).squeeze(1)

        for i in centers:

            start = offsets[i]
            end = start + counts[i]
            m = counts[i]

            idx = torch.arange(start, end, device=device)

            comb = torch.triu_indices(m, m, offset=1, device=device)
            j_idx = idx[comb[0]]
            k_idx = idx[comb[1]]

            # ----- 角度 -----
            vj = rij_vec[j_idx]
            vk = rij_vec[k_idx]

            rj = rij[j_idx]
            rk = rij[k_idx]

            cos_theta = (vj * vk).sum(-1) / (rj * rk)

            P = self.legendre(cos_theta, self.n_ang_l)

            # ----- 径向 -----
            Tj = T_ang[j_idx]
            Tk = T_ang[k_idx]

            radial_part = Tj.unsqueeze(-1) * Tk.unsqueeze(-1)

            # ----- cutoff -----
            weight = fc[j_idx] * fc[k_idx]

            # ----- 元素对 -----
            tj = types[dst[j_idx]]
            tk = types[dst[k_idx]]

            a = torch.minimum(tj, tk)
            b = torch.maximum(tj, tk)

            # 构造 pair_id tensor（避免 Python list comprehension）
            # pair_id = torch.zeros_like(a)
            # for (aa, bb), pid in self.pair_map.items():
            #     mask = (a == aa) & (b == bb)
            #     pair_id[mask] = pid
            pair_id = pair_id_map[a, b]
            # ----- 贡献 -----
            contrib = (
                weight[:, None, None]
                * radial_part
                * P[:, None, :]
            )

            # 按元素对累加
            for pid in range(self.n_pairs):
                mask = (pair_id == pid)
                if mask.any():
                    G3[i, :, :, pid] += contrib[mask].sum(0)

        G3 = G3.reshape(N, -1)

        return torch.cat([G2, G3], dim=1)

    def mic_displacement(self,pos:torch.Tensor, cell:torch.Tensor, edge_index:torch.Tensor) -> torch.Tensor:
        """
        Compute minimum-image displacement vectors under ASE convention.

        Parameters
        ----------
        pos : (N,3) tensor
            Cartesian coordinates.
        cell : (3,3) tensor
            Lattice matrix (row vectors a,b,c) consistent with ASE.
        edge_index : (M,2) tensor
            Atom index pairs (i,j).

        Returns
        -------
        disp : (M,3) tensor
            Minimum-image displacement vectors (cartesian).
        """

        # 取出原子对
        rij = pos[edge_index[:, 1]] - pos[edge_index[:, 0]]  # (M,3)

        # ASE convention: cell rows are lattice vectors
        # fractional = cart @ cell^{-1}
        cell_inv = torch.linalg.inv(cell)

        # 转到分数坐标
        ds = rij @ cell_inv  # (M,3)

        # minimum image
        ds = ds - torch.round(ds)

        # 回到笛卡尔空间
        disp = ds @ cell

        return disp

class NEPDescriptor3bOptimized(torch.nn.Module):
    """
    优化版 NEP descriptor (TorchScript 兼容)
    - 完全向量化的二体和三体计算，消除 Python for 循环
    - scatter_add 替代逐原子迭代
    - GPU 友好，支持反向传播和 torch.jit.script
    """

    def __init__(
        self,
        cutoff: float = 5.0,
        n_radial: int = 8,
        n_ang_radial: int = 6,
        n_ang_l: int = 4,
        atomic_types: torch.Tensor = None,
        dtype=torch.float,
    ):
        super().__init__()

        self.cutoff = cutoff
        self.n_radial = n_radial
        self.n_ang_radial = n_ang_radial
        self.n_ang_l = n_ang_l
        self.dtype = dtype

        # ---- 元素映射 ----
        unique_types = torch.unique(atomic_types)
        type_to_index = {int(t): i for i, t in enumerate(unique_types.tolist())}
        mapped = torch.tensor(
            [type_to_index[int(t)] for t in atomic_types],
            device=atomic_types.device,
            dtype=torch.long,
        )
        self.register_buffer("atomic_types", mapped)
        self.n_types = len(unique_types)

        # ---- pair 映射 (buffer, GPU 友好) ----
        pair_id = torch.full(
            (self.n_types, self.n_types),
            -1,
            dtype=torch.long,
            device=mapped.device,
        )
        idx = 0
        for a in range(self.n_types):
            for b in range(a, self.n_types):
                pair_id[a, b] = idx
                pair_id[b, a] = idx
                idx += 1
        self.register_buffer("pair_id", pair_id)
        self.n_pairs = idx

    # ------------------------------------------------
    # cutoff
    # ------------------------------------------------
    def cutoff_fn(self, r: torch.Tensor) -> torch.Tensor:
        x = r / self.cutoff
        fc = 0.5 * (torch.cos(torch.pi * x) + 1.0)
        return fc * (r <= self.cutoff)

    # ------------------------------------------------
    # Chebyshev (TorchScript 兼容: 用 List[Tensor] + stack)
    # ------------------------------------------------
    def chebyshev(self, x: torch.Tensor, n: int) -> torch.Tensor:
        T: List[torch.Tensor] = [torch.ones_like(x), x]
        for k in range(2, n):
            T.append(2 * x * T[k - 1] - T[k - 2])
        return torch.stack(T[:n], dim=-1)

    # ------------------------------------------------
    # Legendre (TorchScript 兼容)
    # ------------------------------------------------
    def legendre(self, x: torch.Tensor, l: int) -> torch.Tensor:
        P: List[torch.Tensor] = [torch.ones_like(x)]
        if l > 1:
            P.append(x)
        for k in range(2, l):
            P.append(((2 * k - 1) * x * P[k - 1] - (k - 1) * P[k - 2]) / k)
        return torch.stack(P[:l], dim=-1)

    # ------------------------------------------------
    # 向量化构建三体 triplet indices
    # ------------------------------------------------
    @staticmethod
    def _build_triplet_indices(
        src: torch.Tensor, N: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        给定按 src 排好序的边索引，向量化地构造所有 (j, k) 邻居对。
        按邻居数分组批量处理，Python 循环次数 = unique(邻居数)，通常 <20。

        Returns:
            center_idx: 每个三体对应的中心原子 (P,)
            j_idx, k_idx: 排序后边数组中的索引 (P,)
        """
        counts = torch.zeros(N, dtype=torch.long, device=device)
        counts.scatter_add_(0, src, torch.ones_like(src))

        total_pairs = (counts * (counts - 1) // 2).sum().item()
        if total_pairs == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, empty

        offsets = torch.zeros(N + 1, dtype=torch.long, device=device)
        torch.cumsum(counts, dim=0, out=offsets[1:])

        centers = torch.where(counts >= 2)[0]
        c_counts = counts[centers]
        c_offsets = offsets[centers]

        unique_counts, inverse = torch.unique(c_counts, return_inverse=True)

        center_idx_list: List[torch.Tensor] = []
        j_idx_list: List[torch.Tensor] = []
        k_idx_list: List[torch.Tensor] = []

        for uc_idx in range(unique_counts.shape[0]):
            uc_val = unique_counts[uc_idx].item()
            if uc_val < 2:
                continue

            mask = inverse == uc_idx
            atoms = centers[mask]
            atom_offsets = c_offsets[mask]
            n_atoms = atoms.shape[0]

            triu = torch.triu_indices(uc_val, uc_val, offset=1, device=device)
            tj = triu[0]
            tk = triu[1]
            n_comb = tj.shape[0]

            j_global = atom_offsets.unsqueeze(1) + tj.unsqueeze(0)
            k_global = atom_offsets.unsqueeze(1) + tk.unsqueeze(0)
            center_expanded = atoms.unsqueeze(1).expand(n_atoms, n_comb)

            center_idx_list.append(center_expanded.reshape(-1))
            j_idx_list.append(j_global.reshape(-1))
            k_idx_list.append(k_global.reshape(-1))

        if len(center_idx_list) == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, empty

        return torch.cat(center_idx_list), torch.cat(j_idx_list), torch.cat(k_idx_list)

    # ------------------------------------------------
    # forward
    # ------------------------------------------------
    def forward(self, pos: torch.Tensor, cell: torch.Tensor, edge_index: torch.Tensor):
        device = pos.device
        types = self.atomic_types
        if types.device != device:
            types = types.to(device)
        pair_id_map = self.pair_id
        if pair_id_map.device != device:
            pair_id_map = pair_id_map.to(device)
        if edge_index.device != device:
            edge_index = edge_index.to(device)
        N = pos.shape[0]

        src = edge_index[:, 0]
        dst = edge_index[:, 1]

        # ---- 边级别计算 ----
        rij_vec = self.mic_displacement(pos, cell, edge_index)
        rij = torch.norm(rij_vec, dim=1)
        fc = self.cutoff_fn(rij)
        r_scaled = 2.0 * rij / self.cutoff - 1.0

        # ================================================
        # G2: 二体（和原版逻辑完全一致）
        # ================================================
        T_radial = self.chebyshev(r_scaled, self.n_radial)  # (M, R)
        G2_edge = fc.unsqueeze(-1) * T_radial  # (M, R)

        neigh_type = types[dst]
        type_onehot = F.one_hot(neigh_type, num_classes=self.n_types).to(self.dtype)

        G2_edge_expanded = G2_edge.unsqueeze(-1) * type_onehot.unsqueeze(1)
        G2 = torch.zeros(N, self.n_radial, self.n_types, dtype=self.dtype, device=device)
        G2.index_add_(0, src, G2_edge_expanded)
        G2 = G2.reshape(N, -1)

        # ================================================
        # G3: 三体（向量化，scatter_add 替代循环）
        # ================================================

        # 按中心原子排序（使同一中心的边连续）
        order = torch.argsort(src)
        src_s = src[order]
        dst_s = dst[order]
        rij_vec_s = rij_vec[order]
        rij_s = rij[order]
        fc_s = fc[order]

        T_ang = self.chebyshev(2.0 * rij_s / self.cutoff - 1.0, self.n_ang_radial)

        # 向量化构建所有 triplet 索引
        center_idx, j_idx, k_idx = self._build_triplet_indices(src_s, N, device)

        A = self.n_ang_radial
        L = self.n_ang_l
        n_p = self.n_pairs

        if center_idx.shape[0] == 0:
            G3 = torch.zeros(N, A * L * n_p, dtype=self.dtype, device=device)
            return torch.cat([G2, G3], dim=1)

        # ---- 向量化计算所有 triplet 贡献 ----
        vj = rij_vec_s[j_idx]  # (P, 3)
        vk = rij_vec_s[k_idx]  # (P, 3)
        rj = rij_s[j_idx]      # (P,)
        rk = rij_s[k_idx]      # (P,)

        cos_theta = (vj * vk).sum(-1) / (rj * rk + 1e-8)
        cos_theta = cos_theta.clamp(-1.0, 1.0)

        P_leg = self.legendre(cos_theta, L)  # (P, L)

        Tj = T_ang[j_idx]  # (P, A)
        Tk = T_ang[k_idx]  # (P, A)

        weight = fc_s[j_idx] * fc_s[k_idx]  # (P,)

        # ---- 元素对 ----
        tj = types[dst_s[j_idx]]
        tk = types[dst_s[k_idx]]
        a = torch.minimum(tj, tk)
        b = torch.maximum(tj, tk)
        pid = pair_id_map[a, b]  # (P,)

        # ---- 贡献: (P, A, L) ----
        contrib = weight[:, None, None] * (Tj * Tk).unsqueeze(-1) * P_leg.unsqueeze(1)

        # ---- 用 scatter_add 汇总到 G3 (N, A, L, n_pairs) ----
        P_total = contrib.shape[0]
        pid_expanded = pid[:, None, None].expand(P_total, A, L)
        center_exp = center_idx[:, None, None].expand(P_total, A, L)
        a_range = torch.arange(A, device=device).view(1, A, 1).expand(P_total, A, L)
        l_range = torch.arange(L, device=device).view(1, 1, L).expand(P_total, A, L)

        flat_idx = (
            center_exp * (A * L * n_p)
            + a_range * (L * n_p)
            + l_range * n_p
            + pid_expanded
        ).reshape(-1)

        G3_flat = torch.zeros(N * A * L * n_p, dtype=self.dtype, device=device)
        G3_flat.scatter_add_(0, flat_idx, contrib.reshape(-1))
        G3 = G3_flat.reshape(N, -1)

        return torch.cat([G2, G3], dim=1)

    def mic_displacement(
        self, pos: torch.Tensor, cell: torch.Tensor, edge_index: torch.Tensor
    ) -> torch.Tensor:
        rij = pos[edge_index[:, 1]] - pos[edge_index[:, 0]]
        cell_inv = torch.linalg.inv(cell)
        ds = rij @ cell_inv
        ds = ds - torch.round(ds)
        return ds @ cell

class GaussianDiscriminator(torch.nn.Module):
    def __init__(self,mu1,mu2,cov1,cov2):
        super().__init__()
        self.register_buffer("mu1", mu1)
        self.register_buffer("mu2", mu2)
        self.register_buffer("cov1", cov1)
        self.register_buffer("cov2", cov2)
        self.log_norm_const = 2 * math.log(2 * math.pi)

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            mu1 = dicts["TwoGaussianDiscriminator"]["mu1"],
            mu2 = dicts["TwoGaussianDiscriminator"]["mu2"],
            cov1 = dicts["TwoGaussianDiscriminator"]["cov1"],
            cov2 = dicts["TwoGaussianDiscriminator"]["cov2"],
            )

    def gaussian_logpdf_2d(self, x: torch.Tensor, mu: torch.Tensor, cov: torch.Tensor, eps: float = 1e-8):
        """
        x:   (..., 2)
        mu:  (2,)
        cov: (2, 2)
        return: (...,)
        """
        I = torch.eye(2, dtype=cov.dtype, device=cov.device)
        cov = cov + eps * I

        d = x - mu
        cov_inv = torch.linalg.pinv(cov)
        sign, logdet = torch.linalg.slogdet(cov)

        if not torch.all(sign > 0):
            raise ValueError("cov must be positive definite")

        quad = torch.einsum('...i,ij,...j->...', d, cov_inv, d)
        log_norm = 2 * math.log(2 * math.pi) + logdet
        return -0.5 * (log_norm + quad)

    def forward(self,x:torch.Tensor):
        p1,label = self.classify_by_two_gaussians(x,self.mu1,self.cov1,self.mu2,self.cov2)
        return p1
    
    def classify_by_two_gaussians(self, x: torch.Tensor, mu1: torch.Tensor, cov1: torch.Tensor, mu2: torch.Tensor, cov2: torch.Tensor, pi1: float = 0.5, pi2: float = 0.5):
        """
        x: (..., 2)
        return:
            p1_post: (...,)   属于第1个高斯的后验概率
            label:   (...,)   1表示第1类，0表示第2类
        """
        dtype = x.dtype
        device = x.device

        logp1 = self.gaussian_logpdf_2d(x, mu1, cov1) + torch.log(torch.tensor(pi1, dtype=dtype, device=device))
        logp2 = self.gaussian_logpdf_2d(x, mu2, cov2) + torch.log(torch.tensor(pi2, dtype=dtype, device=device))

        logs = torch.stack([logp1, logp2], dim=-1)
        logZ = torch.logsumexp(logs, dim=-1)

        p1_post = torch.exp(logp1 - logZ)
        label = (p1_post > 0.5).long()
        return p1_post, label
