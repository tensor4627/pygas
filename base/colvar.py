import torch
from typing import Dict

class CoordNumCubic(torch.nn.Module):
    def __init__(self,d0, dmax, n_atoms, device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms
        self.d0 = d0
        self.dmax = dmax
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_dict(cls, dicts):
        return cls(
            d0   = dicts["CNCubic"]["d0"],
            dmax = dicts["CNCubic"]["dmax"],
            n_atoms = dicts["Settings"]["n_atoms"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        ratio = (cdist - self.d0) / (self.dmax - self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        switch = ((ratio - 1) ** 2) * (2 * ratio + 1)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return coordNum

    def forward(self,pcvector:torch.Tensor,side_array: torch.Tensor):
        return  self._switch_func(pcvector,side_array[:,0])   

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
    
class Tetrahedral(torch.nn.Module):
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
            switch_func = dicts["Tetrahedral"]["SwitchFunc"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def _switch_func(self, cdist: torch.Tensor,side_start:torch.Tensor):
        switch = self.switch.forward(cdist)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return switch, coordNum

    def forward(self,side_vector:torch.Tensor,side_array: torch.Tensor):
        cdist = torch.norm(side_vector, dim=1)
        switch,cn = self._switch_func(cdist,side_array[:,0])
        print(cdist.argmax(),cdist.max())
        x = side_vector[:,0]
        y = side_vector[:,1]
        z = side_vector[:,2]
        print(switch)
        temp = switch*24*x*y*z/(cdist**3)
        S =  torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        S = torch.scatter_add(0, side_array[:,0], temp)
        return S/cn
    

class Q4Cubic(torch.nn.Module):
    def __init__(self,d0, dmax, n_atoms, device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms
        self.d0 = d0
        self.dmax = dmax
        self.device = device
        self.dtype = dtype

        # 计算常量 a4
        pi = 3.14159265358979
        a44 = (3/16)*(35/pi/2)**(0.5)
        a43 = (-3/8)*(35/pi)**(0.5)
        a42 = (3/8)*(5/pi/2)**(0.5)
        a41 = (-3/8)*(5/pi)**(0.5)
        a40 = (3/16)*(1/pi)**(0.5)
        self.a4 = torch.tensor([a44, a43, a42, a41, a40, -a41, a42, -a43, a44], device=self.device, dtype=self.dtype)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            d0   = dicts["Q4Cubic"]["d0"],
            dmax = dicts["Q4Cubic"]["dmax"],
            n_atoms = dicts["Settings"]["n_atoms"],
            device = dicts["Settings"]["device"],
            dtype = dicts["Settings"]["dtype"]
            )

    def _switch_func(self, side_vector: torch.Tensor,side_start:torch.Tensor):
        cdist = side_vector.norm(2,1)
        ratio = (cdist - self.d0) / (self.dmax - self.d0)
        ratio = torch.clamp(ratio, 0.0, 1.0)
        switch = ((ratio - 1) ** 2) * (2 * ratio + 1)
        coordNum = torch.zeros((self.n_atoms,), device=self.device, dtype=self.dtype)
        coordNum = coordNum.scatter_add(0, side_start, switch)
        return switch, coordNum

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

        y44 = torch.stack((((x2-y2)**2)-4*x2*y2,(4*x*y*(x2-y2))),1)
        y43 = torch.stack((x*(x2-3*y2),y*(3*x2-y2)),1)*z.unsqueeze(1)
        y42 = torch.stack(((x2-y2),(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y41 = torch.stack((x,y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y40 = torch.stack((35*(z2**2)-30*z2*r2+3*r4,0*z),1)
        y4p1 = torch.stack((x,-y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y4p2 = torch.stack(((x2-y2),-(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y4p3 = torch.stack((x*(x2-3*y2),-y*(3*x2-y2)),1)*z.unsqueeze(1)
        y4p4 = torch.stack((((x2-y2)**2)-4*x2*y2,-(4*x*y*(x2-y2))),1)

        y4 = torch.stack((y44,y43,y42,y41,y40,y4p1,y4p2,y4p3,y4p4),dim=0)/r4.reshape(1,-1,1)#(9,nn,2)
        switch = switch.unsqueeze(0).unsqueeze(-1)
        Y4 = switch*y4
        Y4_pa = torch.zeros((y4.shape[0],self.n_atoms,2),device=self.device,dtype =self.dtype)
        Y4_pa = Y4_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(9,-1,2),Y4)
        q4_2_pa = torch.square(self.a4.reshape(-1,1)*torch.norm(Y4_pa,dim=2))#(9,n)
        q4 = torch.norm(q4_2_pa,dim=0)#(n)
        Q4 = q4/cn
        return Q4
    

class Q4(torch.nn.Module):
    def __init__(self,n_atoms,switch_func,device=torch.device("cuda"), dtype=torch.double):
        super().__init__()
        self.n_atoms = n_atoms  
        self.switch = switch_func
        self.device = device
        self.dtype = dtype
        # 计算常量 a4
        pi = 3.14159265358979
        a44 = (3/16)*(35/pi/2)**(0.5)
        a43 = (-3/8)*(35/pi)**(0.5)
        a42 = (3/8)*(5/pi/2)**(0.5)
        a41 = (-3/8)*(5/pi)**(0.5)
        a40 = (3/16)*(1/pi)**(0.5)
        self.a4 = torch.tensor([a44, a43, a42, a41, a40, -a41, a42, -a43, a44], device=self.device, dtype=self.dtype)
    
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
        return switch, coordNum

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

        y44 = torch.stack((((x2-y2)**2)-4*x2*y2,(4*x*y*(x2-y2))),1)
        y43 = torch.stack((x*(x2-3*y2),y*(3*x2-y2)),1)*z.unsqueeze(1)
        y42 = torch.stack(((x2-y2),(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y41 = torch.stack((x,y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y40 = torch.stack((35*(z2**2)-30*z2*r2+3*r4,0*z),1)
        y4p1 = torch.stack((x,-y),1)*z.unsqueeze(1)*(7*z2-3*r2).unsqueeze(1)
        y4p2 = torch.stack(((x2-y2),-(2*x*y)),1)*(7*z2-r2).unsqueeze(1)
        y4p3 = torch.stack((x*(x2-3*y2),-y*(3*x2-y2)),1)*z.unsqueeze(1)
        y4p4 = torch.stack((((x2-y2)**2)-4*x2*y2,-(4*x*y*(x2-y2))),1)

        y4 = torch.stack((y44,y43,y42,y41,y40,y4p1,y4p2,y4p3,y4p4),dim=0)/r4.reshape(1,-1,1)#(9,nn,2)
        switch = switch.unsqueeze(0).unsqueeze(-1)
        Y4 = switch*y4
        Y4_pa = torch.zeros((y4.shape[0],self.n_atoms,2),device=self.device,dtype =self.dtype)
        Y4_pa = Y4_pa.scatter_add(1,side_start.unsqueeze(0).unsqueeze(-1).expand(9,-1,2),Y4)
        q4_2_pa = torch.square(self.a4.reshape(-1,1)*torch.norm(Y4_pa,dim=2))#(9,n)
        q4 = torch.norm(q4_2_pa,dim=0)#(n)
        Q4_ = q4/cn
        return Q4_
    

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
