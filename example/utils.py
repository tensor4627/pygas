import ase
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
import numpy as np
from ase.io import read
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'

# atoms = read("test/GaN-B1-8k.xyz")
def get_pcvector(atoms,cutoff=5,device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),dtype=torch.double):
    i,j,D = neighbor_list("ijD",atoms,cutoff)
    side_array = torch.from_numpy(np.vstack([np.array(i),np.array(j)]).reshape(2,-1).transpose(1,0)).to(device)
    side_vector = torch.from_numpy(np.array(D)).to(device).to(dtype)
    return side_vector,side_array
# _,side_array = get_pcvector(atoms,cutoff=2.5)

def generate_example(atoms,side_array,device,dtype):
    example = {
        "positions": torch.tensor(np.array(atoms.positions),device=device,dtype=dtype),
        "cell": torch.tensor(np.array(atoms.cell),device=device,dtype=dtype),
        "side_array": side_array,
        "cv_traj": 0.1*torch.rand((10,1),device=device,dtype=dtype),
        "saved_cv_nums":torch.tensor(5,device=device,dtype=torch.int)
    }
    return example

def test_script_model(atoms,cutoff,path,device = torch.device("cuda"),dtype =torch.double):
    scpmodel = torch.jit.load(path,map_location=device)
    _,side_array = get_pcvector(atoms,cutoff=cutoff)
    example = generate_example(atoms,side_array,device,dtype)
    opt = scpmodel(example)
    print("CV:",opt["cv_now"])
    return opt

def test_model(atoms,cutoff,model,device = torch.device("cuda"),dtype =torch.double):
    _,side_array = get_pcvector(atoms,cutoff=cutoff)
    example = generate_example(atoms,side_array,device,dtype)
    opt = model(example)
    print("CV:",opt["cv_now"])
    return opt