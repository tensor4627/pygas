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
        

class MonotoneInterp1D(torch.nn.Module):
    def __init__(self, x, y):
        """
        x, y: shape (n,), 单调递增输入
        """
        super().__init__()
        self.x = x.detach().clone().contiguous()
        self.y = y.detach().clone().contiguous()
        self.device = self.x.device

        n = len(x)
        h = x[1:] - x[:-1]
        delta = (y[1:] - y[:-1]) / h

        # 计算导数 d_i (Fritsch–Carlson)
        d = torch.zeros_like(y)
        d[0], d[-1] = delta[0], delta[-1]
        h1, h2 = h[:-1], h[1:]
        delta1, delta2 = delta[:-1], delta[1:]
        mask = delta1 * delta2 > 0
        w1 = 2 * h2 + h1
        w2 = h2 + 2 * h1
        d[1:-1] = torch.where(
            mask,
            (w1 + w2) / (w1 / delta1 + w2 / delta2),
            torch.zeros_like(delta1)
        )

        # 保存区间系数（每段四个系数）
        # 多项式: y = c0 + c1*t + c2*t^2 + c3*t^3
        c0, c1, c2, c3 = [], [], [], []
        for i in range(n - 1):
            dx = h[i]
            dy = y[i+1] - y[i]
            di, di1 = d[i], d[i+1]
            c0.append(y[i])
            c1.append(di * dx)
            c2.append(3*dy - dx*(2*di + di1))
            c3.append(-2*dy + dx*(di + di1))
        self.x0 = x[:-1]
        self.h = h
        self.c0 = torch.stack(c0)
        self.c1 = torch.stack(c1)
        self.c2 = torch.stack(c2)
        self.c3 = torch.stack(c3)
    
    @classmethod
    def from_dict(cls, dicts):
        return cls(
            x = dicts["MonotoneInterp"]["x"].to(dicts["Settings"]["device"]).to(dicts["Settings"]["dtype"]),
            y = dicts["MonotoneInterp"]["y"].to(dicts["Settings"]["device"]).to(dicts["Settings"]["dtype"])
            )
    @torch.no_grad()
    def __call__(self, xq):
        idx = torch.searchsorted(self.x, xq) - 1
        idx = idx.clamp(0, len(self.h) - 1)
        dx = (xq - self.x0[idx]) / self.h[idx]
        # Horner形式计算三次多项式
        yq = self.c0[idx] + dx * (self.c1[idx] + dx * (self.c2[idx] + dx * self.c3[idx]))
        return yq