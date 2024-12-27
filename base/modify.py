import torch
import numpy as np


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