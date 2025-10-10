import torch
from typing import Dict

class WindowArray(torch.nn.Module):
    def __init__(self,length,dim,device,dtype):
        self.data = torch.zeros(size=(length,dim),dtype=dtype,device=device)
        self.count = 0
        self.device = device
        self.dtype = dtype
        self.length = length
        self.idx = 0
        self.loops = 0
        super().__init__()
    
    def add_a_data(self,a_data:torch.Tensor):
        self.data[self.idx]=a_data
        self.count+=1
        self.loops=self.count//self.length
        self.idx = self.count%self.length

    def get_arrays(self):
        new = torch.cat([self.data[self.idx:,:],self.data[:self.idx,:]],dim=0)
        old = self.data[:self.idx,:]
        if self.loops>0:
            return new
        else:
            return old