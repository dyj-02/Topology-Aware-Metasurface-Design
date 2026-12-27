"""Trainable spatial branch. All features at inference are derived from metal geometry."""
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from geometry import rasterize
def inputs(gene):
 # 12 mm full period sampled on 64x64 cell centres, 48 pixels per 9 mm metal window.
 g=np.array(gene,dtype='f')
 a=rasterize(g,48,design_window_mm=9*47/48)
 r=np.pad(a,((0,0),(0,0),(8,8),(8,8)),mode='constant')
 return torch.from_numpy(r)
def turn(a,q):
 return torch.rot90(a.flip(-1) if q>=4 else a,-(q%4),(-2,-1))
def lattice(a):
 # 8 x 8 local tokens with sub-cell geometric information.
 p=F.avg_pool2d(a,2)
 return F.pixel_unshuffle(p,4).permute(0,2,3,1).contiguous()
class Block(nn.Module):
 def __init__(self):
  super().__init__()
  self.norm=nn.LayerNorm(64)
  self.proj=nn.Sequential(nn.Linear(64,96),nn.SiLU(),nn.Linear(96,64))
  self.spatial=nn.Sequential(nn.Linear(64,48),nn.SiLU(),nn.Linear(48,64))
 def forward(self,h):
  a=h+self.spatial(self.norm(h).transpose(1,2)).transpose(1,2)
  return a+self.proj(a)
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  self.embed=nn.Linear(32,64)
  self.pos=nn.Parameter(torch.randn(1,64,64)*.035)
  self.blocks=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(64))
  self.squeeze=nn.Sequential(nn.Linear(64,12),nn.SiLU())
  self.local=nn.Sequential(nn.Linear(768,256),nn.LayerNorm(256),nn.SiLU())
  self.shared=nn.Sequential(nn.Dropout(.12),nn.Linear(1536,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.18),nn.Linear(384,33*16))
  self.mix=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16))
  self.out=nn.Linear(16,4)
  self.register_buffer('mu',torch.zeros(1,33,4));self.register_buffer('sd',torch.ones(1,33,4))
 def features(self,patch):
  return self.blocks(self.embed(patch.reshape(-1,64,32))+self.pos)
 def decode(self,latent,h):
  a=self.local(self.squeeze(h).flatten(1))
  v=self.shared(torch.cat((latent.flatten(1),a),1)).reshape(-1,33,16)
  v=v+self.mix(v)
  p=(self.out(v)*self.sd+self.mu).reshape(-1,33,2,2).transpose(1,2).contiguous()
  return p,v
 def forward(self,latent,patch):
  return self.decode(latent,self.features(patch))[0]
