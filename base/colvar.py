import torch
from typing import Dict
from ase.io import read
import numpy as np
from ase import data as ase_data
from ase.data import atomic_numbers

class CoordNum(torch.nn.Module):
    def __init__(self,n_atoms,switch_func, device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms
        self.switch = switch_func
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            n_atoms = dicts["Settings"]["n_atoms"],
            switch_func = dicts["CN"]["SwitchFunc"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return coordNum

    def forward(self,side_vector:torch.Tensor,side_array: torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_array[:,0], switch)
        return coordNum
    
# class EnvSim(torch.nn.Module):
#     def __init__(self, sel_lambda ,n_atoms,cutoff, sigma,ref_path,atomic_numbers:torch.Tensor,device=torch.device("cuda"), dtype=torch.double):
#         super().__init__()
#         self.n_atoms = n_atoms
#         self.sigma2 = sigma**2
#         self.sel_lambda = sel_lambda
#         ref_frames = read(ref_path,":")
#         num_list = []
#         position_list = []
#         ref_type_list = []
#         self.cutoff = cutoff
#         self.atomic_numbers = atomic_numbers.to(device).to(dtype)
#         for atoms in ref_frames:
#             num_list.append(len(atoms.numbers))
#             position_list.append(atoms.get_positions())
#             center_number = []
#             if "center" not in atoms.arrays:
#                 raise KeyError("EnvSim reference should have center atom type")
#             for symbol in atoms.arrays["center"]:
#                 center_number.append(ase_data.atomic_numbers[symbol])
#             atom_type = np.stack((np.array(atoms.numbers),np.array(center_number)),axis=1)
#             ref_type_list.append(atom_type)
        
#         self.device =device
#         self.dtype = dtype
#         self.ref_nums = torch.from_numpy(np.array(num_list)).to(device).to(torch.long)
#         self.ref_pos = torch.from_numpy(np.vstack(position_list)).to(device).to(dtype)
#         self.ref_types = torch.from_numpy(np.vstack(ref_type_list)).to(device).to(dtype)
            

#     @classmethod
#     def from_dict(cls, dicts):
#         this_lambda = dicts["EnvSim"]["lambda"] if "lambda" in dicts["EnvSim"] else 100
#         this_sigma = dicts["EnvSim"]["sigma"] if "sigma" in dicts["EnvSim"] else 0.2
#         return cls(n_atoms = dicts["Settings"]["n_atoms"],
#                    sel_lambda = this_lambda,
#                    sigma = this_sigma,
#                    cutoff = dicts["EnvSim"]["cutoff"],
#                    ref_path = dicts["EnvSim"]["ref_path"],
#                    device = dicts["Settings"]["device"],
#                    dtype = dicts["Settings"]["dtype"],
#                    atomic_numbers = dicts["Info"]["atomic_numbers"]
#                    )    

#     def forward(self,pcvector:torch.Tensor,side_array: torch.Tensor):
#         cdist = pcvector.norm(2,1)
#         cutoff_mask = cdist<self.cutoff
#         cpcv = pcvector[cutoff_mask]
#         csa = side_array[cutoff_mask]

#         bond_numbers = self.atomic_numbers[csa]
#         pos_sim  = torch.cdist(cpcv,self.ref_pos) #(NL,*ref_pos.size(0))
#         type_sim = torch.cdist(bond_numbers,self.ref_types)#(NL,*ref_pos.size(0))
#         print(pos_sim.min())
#         q_mat = torch.exp(-(pos_sim**2+5*type_sim**2)/(4*self.sigma2))# if type_sim != 0,it will be bigger than 5,so sigma return to 0 quickly
#         q_each = self.split_sum(q_mat,split_sizes=self.ref_nums)/self.ref_nums.unsqueeze(0)#(NL,ref_nums.size(0))
#         q_each_pa = torch.zeros((self.n_atoms,self.ref_nums.size(0)), device=self.device, dtype=self.dtype)
#         q_each_pa = q_each_pa.scatter_add(0, csa[:,0].unsqueeze(-1).expand(-1,self.ref_nums.size(0)), q_each) #(n_atoms,ref_nums.size(0))
#         # q_ref = self.split_sum(q_each,split_sizes=self.ref_nums)/self.ref_nums.unsqueeze(0)#(n_atoms,ref_nums.size(0))
#         s = torch.log(torch.sum(torch.exp(self.sel_lambda*q_each_pa),1))/self.sel_lambda
#         return s
#     def split_sum(self,tensor: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
#         """
#         将形状为 (M, N) 的张量按指定的 split_sizes 分组求和，得到形状为 (M, K) 的张量。

#         Args:
#             tensor (torch.Tensor): 输入张量，形状为 (M, N)。
#             split_sizes (torch.Tensor): 分割大小的一维张量，长度为 K，且 sum(split_sizes) == N。

#         Returns:
#             torch.Tensor: 分组求和后的张量，形状为 (M, K)。
#         """
#         M, N = tensor.shape
#         K = split_sizes.numel()
        
#         # 确保 split_sizes 的总和等于 N
#         assert split_sizes.sum().item() == N, "split_sizes 的总和必须等于 N"
        
#         # 创建分组索引
#         group_index = torch.repeat_interleave(torch.arange(K, device=tensor.device), split_sizes)
#         # group_index 形状为 (N,)
        
#         # 初始化输出张量
#         output = torch.zeros((M, K), dtype=tensor.dtype, device=tensor.device)
        
#         # 将 group_index 扩展到 (M, N) 以匹配输入张量的第一维度
#         index = group_index.unsqueeze(0).expand(M, -1)  # 形状为 (M, N)
        
#         # 使用 scatter_add 进行分组求和
#         output = output.scatter_add(1, index, tensor)
        
#         return output


class Q4(torch.nn.Module):
    def __init__(self,n_atoms,switch_func,device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms  
        self.switch = switch_func
        self.device = device
        self.dtype = dtype
        # 计算常量 a4
        pi = 3.14159265358979
        self.a44 = (3/16)*(35/pi/2)**(0.5)
        self.a43 = (-3/8)*(35/pi)**(0.5)
        self.a42 = (3/8)*(5/pi/2)**(0.5)
        self.a41 = (-3/8)*(5/pi)**(0.5)
        self.a40 = (3/16)*(1/pi)**(0.5)
        # self.a4 = torch.tensor([a44, a43, a42, a41, a40, -a41, a42, -a43, a44], device=self.device, dtype=self.dtype)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms = dicts["Settings"]["n_atoms"],
                   switch_func = dicts["Q4"]["SwitchFunc"],
                   device = dicts["Settings"]["device"],
                   dtype = dicts["Settings"]["dtype"]
                   )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        cutoff_tensor = 1e-4*torch.ones((self.n_atoms,), device=self.device, dtype=self.dtype)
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
        # r4 = r4+torch.tensor([1e-6],dtype=self.dtype,device=self.device)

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
        Y4_pa = torch.zeros((y4.shape[0],self.n_atoms,2),device=self.device,dtype =self.dtype)
        Y4_pa = Y4_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(9,-1,2),Y4).norm(2,-1) #(9,n)
        q4 = Y4_pa.norm(2,0)
        return q4/cn
    

class Q6(torch.nn.Module):
    def __init__(self,n_atoms,switch_func,device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms  
        self.switch = switch_func
        self.device = device
        self.dtype = dtype
        # 计算常量 a4
        pi = 3.14159265358979
        a66 = (1/64)*(3003/pi)**(0.5)
        a65 = (-3/32)*(1001/pi)**(0.5)
        a64 = (3/32)*(91/pi/2)**(0.5)
        a63 = (-1/32)*(1365/pi)**(0.5)
        a62 = (1/64)*(1365/pi)**(0.5)
        a61 = (-1/16)*(273/pi/2)**(0.5)
        a60 = (1/32)*(13/pi)**(0.5)
        self.a6 = torch.tensor([a66, a65, a64, a63, a62, a61, a60, -a61, a62,-a63,a64,-a65,a66], device=self.device, dtype=self.dtype)
        self.conj = torch.tensor([1,-1],device=self.device,dtype=self.dtype)
    @classmethod
    def from_dict(cls, dicts):
        return cls(n_atoms = dicts["Settings"]["n_atoms"],
                   switch_func = dicts["Q6"]["SwitchFunc"],
                   device = dicts["Settings"]["device"],
                   dtype = dicts["Settings"]["dtype"]
                   )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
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

        Sp0 = (231*z4*z2-315*z4+105*z2-5).unsqueeze(1)*torch.tensor([1,0],device=self.device,dtype=self.dtype).reshape(-1,2)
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
        Y6_pa = torch.zeros((13,self.n_atoms,2),device=self.device,dtype =self.dtype)
        Y6_pa = Y6_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(13,-1,2),Y6)
        q6_2_pa = torch.square(self.a6.reshape(-1,1)*torch.norm(Y6_pa,dim=2))#(13,n)
        q6 = torch.norm(q6_2_pa,dim=0)#(n)
        Q6_ = q6/cn
        return Q6_
    

class Volume(torch.nn.Module):
    def __init__(self,scale,device=torch.device("cuda"), dtype=torch.double):
        super().__init__()  
        self.device = device
        self.dtype = dtype
        self.scale = scale

    @classmethod
    def from_dict(cls, dicts):
        return cls(scale = dicts["Volume"]["div_factor"],device = dicts["Settings"]["device"],dtype = dicts["Settings"]["dtype"])

    def forward(self,cell)->torch.Tensor:
        return torch.linalg.det(cell)/self.scale
    
class CellParam6d(torch.nn.Module):
    def __init__(self,scale,device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.scale = scale
        self.triu_index = torch.tensor([0,4,8,1,2,5],device=device,dtype=torch.long)

    @classmethod
    def from_dict(cls, dicts):
        return cls(scale = dicts["CellParam6d"]["div_factor"],device = dicts["Settings"]["device"],dtype = dicts["Settings"]["dtype"])
    
    def forward(self,cell)->torch.Tensor:
        return self.trans33to6(cell)/self.scale

    def trans33to6(self,cell:torch.Tensor)->torch.Tensor:
        symcell = 0.5*(cell+cell.T)
        h_param = symcell.flatten()[self.triu_index]
        return h_param

class Tetrahedral(torch.nn.Module):
    def __init__(self,n_atoms,cutoff, device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms
        self.cutoff = cutoff
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            n_atoms = dicts["Settings"]["n_atoms"],
            cutoff = dicts["Tetrahedral"]["cutoff"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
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
        q = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        q = q.scatter_add(0, angle_array, temp)
        q = 1-3/8*q
        return q
    
class EnvSim(torch.nn.Module):
    def __init__(self,device=torch.device("cuda"),dtype=torch.double,sigma=0.2,lambda_ = 100, ref_path="EnvSimReferences.xyz",atoms_path="model.xyz",type_weight=0) -> None:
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
        self.typewise_vector = torch.from_numpy(np.stack((neighbor_atoms,center_atoms),axis=1)).to(device).to(dtype)
        self.atoms_numbers = torch.from_numpy(model_atoms.numbers).to(device).to(dtype)
        self.n_atoms =len(model_atoms.numbers)
        self.device = device
        self.dtype = dtype
        self.type_weight = type_weight

        seg_nums = np.array([len(_atoms.numbers) for _atoms in ref_env])
        self.seg_nums = torch.from_numpy(seg_nums).to(device).to(dtype)
        self.sigma = sigma
        self.lambda_ = lambda_
        self.all_pos = torch.from_numpy(np.concatenate([_atoms.positions for _atoms in ref_env],axis=0)).to(device).to(dtype)
        seg_points = np.cumsum(seg_nums)
        self.seg_points = torch.from_numpy(np.insert(seg_points,0,0)).to(device).to(torch.long)
        self.cutoff = torch.norm(self.all_pos,dim=1).max()+3*sigma

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            sigma = dicts["EnvSim"]["sigma"],
            lambda_ = dicts["EnvSim"]["lambda"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"],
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
        output =torch.zeros((self.n_atoms,self.seg_nums.shape[0]),dtype=self.dtype,device=self.device)
        rho_matrix = torch.exp(-(dis2+self.type_weight*type_dis2)/(4*self.sigma*self.sigma))
        # rho_matrix = torch.exp(-(dis2+type_dis2)/(4*self.sigma*self.sigma))
        rho_each = torch.vstack([torch.sum(rho_matrix[:,self.seg_points[i]:self.seg_points[i+1]],1) for i in range(len(self.seg_nums))]).transpose(1,0)
        output = output.scatter_add(0,cutoff_side_array[:,0].unsqueeze(-1).expand(-1,rho_each.shape[1]),rho_each)
        output = (1/self.lambda_)*torch.log(torch.sum(torch.exp(self.lambda_*output/self.seg_nums.reshape(1,-1)),-1))
        return output
    