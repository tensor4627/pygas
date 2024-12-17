import torch
from base import *
from ase.io import read
from example.utils import *

atoms = read("example/model-source/C-cd.xyz")
multiConfig = {
    "Settings":{
        "n_atoms":len(atoms.numbers),
        "device":torch.device("cuda"),
        "dtype":torch.double,
        "cv_size": 2
    },
    "Info":{
        "atomic_numbers":torch.from_numpy(atoms.get_atomic_numbers()),
        "valuable_bonds_numbers":torch.tensor([[6,6]])
    },
    "CN":{"SwitchFunc":LessThanRational(d0 = 0,r0 = 2.2)},
    "Volume":{"div_factor":1000/(7.8125)}, # convert to nm^3
    "MetaDGaussianBias":{
        "sigma":torch.tensor([0.2,0.15]),# 单位问题，需要调整。
        "weight":torch.tensor(0.05),
        "scale":torch.tensor([1,1]),
    },
        "FlexibleWallBias":{
        "lb":torch.tensor([7.25,0]),
        "ub":torch.tensor([100,7.75]),
        "lk":torch.tensor([1000,0]),
        "uk":torch.tensor([0,1000]),
        "lstep":torch.tensor([0,0]),
        "ustep":torch.tensor([0,0]),
        "interval":0,
    },
}

class MultiCVMetaD(TorchMetaD):
    def __init__(self, dicts):
        super().__init__(dicts)
        # NeighborList
        self.neighbor = PCVectorTypesFilter.from_dict(dicts)

        # CV
        self.cn = CoordNum.from_dict(dicts)
        self.vol = Volume.from_dict(dicts)

        # SwitchFunc
        self.swcn = Mean()

        # Bias
        self.metad = MetaDGaussianBias.from_dict(dicts)
        self.cnwall = FlexibleWallBias.from_dict(dicts)


    def _cal_bias(self, pos, cell, side_array, cv_traj):
        # get typewise neighbor_list
        pcvector,side_array = self.neighbor.forward(pos,cell,side_array)
        
        # calculate CV
        cn = self.cn.forward(pcvector,side_array)
        cn_mean = self.swcn.forward(cn)
        vol = self.vol.forward(cell)
        
        # group MultiCV
        now_cv = torch.stack((cn_mean,vol),dim=0).reshape(-1)
        cv_save = now_cv.detach().clone()
        
        # calculate Bias
        bias = self.metad.forward(now_cv,cv_traj)#+0*cell.sum()+0*pos[0,:].sum() # for unused parameter
        return bias,cv_save
    
model =MultiCVMetaD(multiConfig)
model.eval()

path = "example/GASCVModel-CarbonCD.pt"
scripted_model = torch.jit.script(model)
scripted_model.save(path)

test_script_model(atoms,cutoff=5,path = path,device=multiConfig["Settings"]["device"],dtype=multiConfig["Settings"]["dtype"])