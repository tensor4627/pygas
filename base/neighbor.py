import torch
class PCVectorLB(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    @classmethod
    def from_dict(cls, dicts):
        return cls()
    
    def forward(self,pos:torch.Tensor,cell:torch.Tensor,side_array:torch.Tensor):
        d_cell = cell.detach()
        inv_cell = torch.linalg.inv(d_cell)
        side_start = side_array[:,0]
        side_end = side_array[:,1]
        disvec = pos[side_end]-pos[side_start]
        fractional_delta = torch.matmul(disvec, inv_cell)
        fractional_delta = fractional_delta - torch.round(fractional_delta)
        pcvec = torch.matmul(fractional_delta, cell)

        return pcvec
    

class PCVectorTypesFilter(torch.nn.Module):
    def __init__(self,numbers,bonds,device = torch.device("cuda")):
        super().__init__()
        self.atomic_numbers = numbers.to(device).to(torch.long) #shape = n_atoms
        self.bonds = bonds.to(device).to(torch.long)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(dicts["Info"]["atomic_numbers"],dicts["Info"]["valuable_bonds_numbers"],device =dicts["Settings"]["device"])
    
    def forward(self,pos:torch.Tensor,cell:torch.Tensor,side_array:torch.Tensor):
        bond_number = self.atomic_numbers[side_array]
        vbonds_mask = (bond_number.unsqueeze(1)==self.bonds.unsqueeze(0)).all(dim=2).any(dim=1)
        filter_side_array = side_array[vbonds_mask]
        d_cell = cell.detach()
        inv_cell = torch.linalg.inv(d_cell)
        side_start = filter_side_array[:,0]
        side_end = filter_side_array[:,1]
        disvec = pos[side_end]-pos[side_start]
        fractional_delta = torch.matmul(disvec, inv_cell)
        fractional_delta = fractional_delta - torch.round(fractional_delta)
        pcvec = torch.matmul(fractional_delta, d_cell)
        return pcvec,filter_side_array