"""All methods accept only geometry tensors. Heads are independent readouts for training or diagnostics."""
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
def turn(x,q):return torch.rot90(x.flip(-1) if q>=4 else x,-(q%4),(-2,-1))
def unturn(x,q):
 a=torch.rot90(x,q%4,(-2,-1));return a.flip(-1)if q>=4 else a
def conv(a,b,k=3,s=1):
 return nn.Sequential(nn.Conv2d(a,b,k,s,padding=k//2,bias=False,padding_mode='circular'),nn.GroupNorm(8,b),nn.SiLU())
class Block(nn.Module):
 def __init__(self,a):
  super().__init__();self.k=nn.Sequential(conv(a,a),nn.Conv2d(a,a,3,padding=1,bias=False,padding_mode='circular'),nn.GroupNorm(8,a))
 def forward(self,x):return x+.4*self.k(x)
class Spatial(nn.Module):
 def __init__(self):
  super().__init__()
  self.local=nn.Sequential(conv(32,48,1),Block(48),Block(48))
  self.middle=nn.Sequential(conv(48,64,3,2),Block(64),Block(64))
  self.deep=nn.Sequential(conv(64,96,3,2),Block(96),Block(96))
  self.fuse=nn.Sequential(conv(96+64,64,1),Block(64))
  self.field=nn.Sequential(conv(64+48,64,1),Block(64),nn.Conv2d(64,132,1))
  self.fc=nn.Sequential(nn.Flatten(),nn.Linear(96*16,256),nn.LayerNorm(256),nn.SiLU())
  self.global_head=nn.Sequential(nn.Dropout(.1),nn.Linear(256,65))
 def features(self,x):
  a=self.local(F.pixel_unshuffle(x,4))
  b=self.middle(a);c=self.deep(b);emb=self.fc(c)
  return a,b,c,emb
 def forward(self,x):
  a,b,c,h=self.features(x)
  u=self.fuse(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
  m=self.field(torch.cat([a,F.interpolate(u,scale_factor=2)],1))
  return m.reshape(-1,4,33,16,16),self.global_head(h),h
def build_input(gene):
 from geometry import rasterize
 z=rasterize(np.asarray(gene,dtype=np.float32),48,design_window_mm=9*47/48)
 return torch.from_numpy(np.pad(z,((0,0),(0,0),(8,8),(8,8))))

