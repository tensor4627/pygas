import sys
sys.path.append("../")
import torch
from base import *
from ase.io import read,write
from example.utils import *
import matplotlib.pyplot as plt

atoms = read("../test/other-source/sample0.xyz")
# atoms = read("../test/other-source/w-init-larger.xyz")
# atoms = read("../test/other-source/w-init.xyz")
print(len(atoms))
kJ_per_mol =1/96 #eV
Kb = 8.617343E-5 #eV/K
multiConfig = {
    "Settings":{
        "n_atoms":len(atoms),
        "dtype":torch.double,
        "cv_size": 1
    },
    "Info":{
        "atomic_numbers":torch.from_numpy(atoms.get_atomic_numbers()),
        "valuable_bonds_numbers":torch.tensor([[8,8]])
    },
    "CN":{"SwitchFunc":LessThanRationalProtect(d0 = 2.2,r0 =0.8,cutoff=6)},
    "PairEntropy":{
        "sigma":0.1,
        "r_ic":0.01,
        "r_oc":5.01,
        "dx":0.1,
    },
    "Q6":{"SwitchFunc":LessThanCubic(d0 = 3,dmax=3.5)},
    "WTMetaDGaussianBias":{
        "sigma":torch.tensor([0.1]),# 注意单位跟随cv
        "weight":torch.tensor(0.4)*kJ_per_mol,
        "scale":torch.tensor([1]),
        "bias_factor": 12,
        "temp": 300,
        "clamp_factor":5
    },

    "FlexibleWallBias":{
        "lb":torch.tensor([-10,-1.4]),
        "ub":torch.tensor([10,-1.4]),
        "lk":torch.tensor([0,200])*kJ_per_mol,
        "uk":torch.tensor([0,200])*kJ_per_mol,
        "lstep":torch.tensor([0,0]),
        "ustep":torch.tensor([0,0]),
        "interval":0,
        "lgrow":0,
        "ugrow":0
    },
}


class MultiCVMetaD(WTMetaDProcedure):
    def __init__(self, dicts):
        super().__init__(dicts)
        # NeighborList
        # self.neighbor = PCVectorLB()
        self.neighbor = PCVectorTypesFilter.from_dict(dicts)
        # CV
        # self.q6new = Q6new.from_dict(dicts)
        # self.q6 = Q6.from_dict(dicts)
        self.pe = PairEntropy.from_dict(dicts)
        self.pe.n_atoms =torch.tensor(192)
        self.kb = Kb
        # Bias
        self.wtbias = WTMetaDGaussianBias.from_dict(dicts)
        self.uwall = FlexibleWallBias.from_dict(dicts)

    def _cal_bias(self, pos, cell, side_array, cv_traj,bias_traj):
        pcvector,side_array = self.neighbor.forward(pos,cell,side_array)
        # q6_new = self.q6new.global_q6(pcvector,side_array).view(-1)
        pe = self.pe.forward(pcvector,cell).view(-1)/self.kb
        #now_cv = torch.cat((q6_new,pe),dim=0)
        now_cv = pe
        cv_save = now_cv.detach().clone()
        # uwall = self.uwall.forward(now_cv,cv_traj)
        bias = self.wtbias.forward(now_cv,cv_traj,bias_traj)+0*cell.sum() # 为了将cell也附加在梯度上生成全 0 张量()
        return bias,cv_save

model =MultiCVMetaD(multiConfig)
model.eval()
path = "./water-pe-576.pt"
scripted_model = torch.jit.script(model)
scripted_model.save(path)


def get_pcvector(atoms,cutoff=5.3,device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),dtype=torch.double):
    i,j,D = neighbor_list("ijD",atoms,cutoff)
    side_array = torch.from_numpy(np.vstack([np.array(i),np.array(j)]).reshape(2,-1).transpose(1,0)).to(device)
    side_vector = torch.from_numpy(np.array(D)).to(device).to(dtype)
    return side_vector,side_array


device="cpu"
dtype=multiConfig["Settings"]["dtype"]
_,side_array = get_pcvector(atoms,cutoff=5.3,device=device)
example = {
    "positions": torch.tensor(np.array(atoms.positions),device=device,dtype=dtype),
    "cell": torch.tensor(np.array(atoms.cell),device=device,dtype=dtype),
    "side_array": side_array,
    "cv_traj": torch.from_numpy(np.loadtxt("real.txt")[:,:1]).to(device).to(dtype),
    "bias_traj":torch.from_numpy(np.loadtxt("real.txt")[:,3]).to(device).to(dtype),
    "saved_cv_nums":torch.tensor(5,device=device,dtype=torch.int)
}
model.to(device)
# opt = model(example)
opt = torch.jit.load(path).to(device)(example)
print("CV:",opt["cv_now"],opt["bias"])
import matplotlib.pyplot as pl
x = opt["cv_now"].cpu().numpy().reshape(-1)