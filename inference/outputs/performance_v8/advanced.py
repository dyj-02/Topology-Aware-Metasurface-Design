from torch import nn
import torch
class Advanced(nn.Module):
 """Stationary compression along moment order and frequency-local attention."""
 def __init__(self,k,n,l,f,aux):
  super().__init__();self.f=f;self.aux=aux
  for name,size in [('mu',(f,2)),('sd',(f,2)),('c',(n,l)),('s',(n,l))]:self.register_buffer(name,torch.zeros(size))
  self.emb=nn.Sequential(nn.Dropout(.06),nn.Linear(l,160),nn.LayerNorm(160),nn.SiLU(),nn.Dropout(.12),nn.Linear(160,96))
  self.direct=nn.Sequential(nn.Linear(n*96,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.21))
  self.ctx=nn.Sequential(nn.Linear(320,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.22))
  self.q=nn.Linear(320,f*48)
  self.val=nn.Linear(96,48);self.key=nn.Linear(96,48)
  self.bias=nn.Parameter(torch.zeros(1,f,n))
  self.reg=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
  self.skip=nn.Linear(320,f*2);self.pos=nn.Parameter(torch.randn(1,n,96)*.1)
  # Diagonal projections separately and symmetrically encoded. No port label transformations.
  self.axes=nn.Sequential(nn.Linear(l//4,96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,48))
  self.cross=nn.Sequential(nn.Linear(144,96),nn.LayerNorm(96),nn.SiLU())
  if aux=='guided':
   self.loc=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.24),nn.Linear(768,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,96))
   self.link=nn.Linear(96,96)
 def forward(self,x,h=None):
  t=((x-self.c)/self.s).clamp(-6,6)
  a,b=t.view(len(x),x.shape[1],4,-1)[:,:,:2].unbind(2)
  a=self.axes(a);b=self.axes(b)
  v=self.emb(t)+self.pos+.4*self.cross(torch.cat([a,b,a*b],2))
  if self.aux=='guided':
   z=self.loc(h.view(-1,4,768));v=v+.7*((self.link(v)@z.transpose(1,2)*.102).softmax(-1)@z)
  u=self.direct(v.flatten(1));u=u+self.ctx(u)
  q=self.q(u).view(-1,self.f,48)
  w=(self.bias+.145*q@self.key(v).transpose(1,2)).softmax(-1)
  y=self.reg(torch.cat([q,w@self.val(v)],2))+.2*self.skip(u).view(-1,self.f,2)
  return y.float()*self.sd+self.mu

