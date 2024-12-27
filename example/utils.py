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


def test_cv_pca(cv_traj:torch.Tensor,k = 1):
    mean = cv_traj.mean(dim=0)
    std = cv_traj.std(dim=0)
    cv_std = (cv_traj-mean)/std

    cov_matrix = torch.mm(cv_std.T, cv_std) / (cv_std.shape[0] - 1)
    # 3. 特征值分解
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)

    # 4. 按特征值降序排列
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]

    # 5. 选择主成分
    W = eigenvectors[:, :k]  # 投影矩阵

    # 6. 数据投影到低维空间
    Z = torch.mm(cv_std, W)  # 降维后的数据

    # 7. 从低维空间重建数据
    X_reconstructed_std = torch.mm(Z, W.T)  # 投影回标准化空间

    # 8. 反标准化到原始空间
    X_reconstructed = X_reconstructed_std * std + mean

    return W,X_reconstructed-cv_traj

def cv_pca(cv_traj:torch.Tensor,k = 1):
    mean = cv_traj.mean(dim=0)
    std = cv_traj.std(dim=0)
    cv_std = (cv_traj-mean)/std

    cov_matrix = torch.mm(cv_std.T, cv_std) / (cv_std.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
    sorted_indices = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    W = eigenvectors[:, :k]
    return W,mean,std



def normalize_by_pca(cvs:torch.Tensor,weight:torch.Tensor,mean:torch.Tensor,std:torch.Tensor):
    cv_std = (cvs-mean)/std
    return torch.mm(cv_std,weight)
    