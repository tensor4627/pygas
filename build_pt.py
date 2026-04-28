import sys
sys.path.append("../")
import torch
from base import *
from ase.io import read,write
from example.utils import *
atoms = read("./test/other-source/CH-8k.xyz")
script_path = "./CH-8k.pt"

#simulation configurations
multiConfig = {
    "Settings":{
        "n_atoms":len(atoms.numbers),#
        "device":torch.device("cuda"),#
        "dtype":torch.double,#
        "cv_size": 1, # the dimension of the total CV.
    },
    "Info":{
        "atomic_numbers":torch.from_numpy(atoms.get_atomic_numbers()),#
        "valuable_bonds_numbers":torch.tensor([[6,6]]),#add bond types to be considered in NeighborLists, e.g. Ga-N and N-Ga
        "cell_factor":1
    },
    "CN":{"SwitchFunc":LessThanRationalProtect(d0 = 1.69,r0 = 0.1,cutoff=2)},
    "WTMetaDGaussianBias":{
        "sigma":torch.tensor([10]),# keep the same dim and order as CVs
        "weight":torch.tensor(3)*1e-3*len(atoms),
        "scale":torch.tensor([1]),# set scale=0 for some CVs if you don't want to add bias on them, e.g. cell parameters
        "clamp_factor":7,
        "bias_factor":10,
        "temp":3000
    },
    "MoreThanCubic": {
        "d0": 2.0,
        "dmax": 2.5
    }

    #     "FlexibleWallBias":{
    #     "lb":torch.tensor([4]),
    #     "ub":torch.tensor([6]),
    #     "lk":torch.tensor([100]),
    #     "uk":torch.tensor([100]),
    #     "lstep":torch.tensor([0.]),
    #     "ustep":torch.tensor([0.]),
    #     "interval":500,
    # },
}

class MultiCVMetaD(TorchWTMetaD):
    def __init__(self, dicts):
        super().__init__(dicts)
        # NeighborList
        # self.neighbor = PCVectorLB()
        self.n_atoms = dicts["Settings"]["n_atoms"]
        self.neighbor = PCVectorTypesFilter.from_dict(dicts)
        # CV
        self.cn = CoordNum.from_dict(dicts)
        self.cv_morethan = MoreThanCubic.from_dict(dicts)
        # self.vol = Volume.from_dict(dicts)
        # Bias
        self.metad = FFWTMetaDGaussianBias.from_dict(dicts)
        # self.fwall = FlexibleWallBias.from_dict(dicts)


    def _cal_bias(self, pos, cell, side_array, cv_traj,bias_traj):
        pcvector,side_array = self.neighbor.forward(pos,cell,side_array)
    
        cn = self.cn.forward(pcvector,side_array)
        # cn_mean = cn.mean().unsqueeze(0)
        # cv2 = torch.linalg.norm(cell,dim=1)
        # now_cv = torch.stack((cv1,cv2),dim=0).reshape(-1)
        cn_more = self.cv_morethan.forward(cn)
        cn_sum = cn_more.sum()
        now_cv = cn_sum.unsqueeze(0)
        cv_save = now_cv.detach().clone() # for saving the CV trajectory without gradient information
        bias = self.metad.forward(now_cv,cv_traj,bias_traj)+0*cell.sum() # 为了将cell也附加在梯度上生成全 0 张量()
        return bias,cv_save

build_and_save(MultiCVMetaD, multiConfig, script_path, atoms, cutoff=3, needs_bias_traj=True)
