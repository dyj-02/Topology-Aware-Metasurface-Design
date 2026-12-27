from features import *
from torch import nn
from model import inputs,lattice
arms=['gate','local','pair']
seeds=[73,311,903]
def patches(g,device):
 x=inputs(g).to(device)
 return torch.stack([lattice(turn(x,q)).reshape(len(g),-1) for q in range(8)]).half()
def prepare(x,r,arm,control):
 # Replace only the secondary feature path with deterministic geometry, keeping capacity identical.
 h=x[:,:,:1280]
 if arm=='local':
  u=x[:,:,2816:] if not control else torch.cat([r,r[:,:,:1024]],-1)
 else:
  u=x[:,:,1280:2816] if not control else torch.cat([r[:,:,:1024],r[:,:,1024:].unflatten(-1,(512,2)).mean(-1)],-1)
 a=torch.cat([h,u],-1)
 if arm=='pair':
  a=torch.stack([a[::2].float().mean(0),a[1::2].float().mean(0)])
  a=torch.cat([a,a.flip(0)],-1)
 return a
class Net(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm;self.register_buffer('basis',(1-(torch.arange(33)[:,None]/4-torch.arange(9)).abs()).relu())
  self.main=nn.Sequential(nn.Dropout(.12),nn.Linear(1280,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.16),nn.Linear(384,33*24))
  if arm=='local':
   self.local=nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1))
   self.keys=nn.Linear(128,24);self.values=nn.Linear(128,24)
   self.pos=nn.Parameter(torch.randn(1,4,128)*.08)
   self.trend=nn.Linear(512,33*8)
   self.pool=nn.Linear(32,24)
  else:
   self.aux=nn.Sequential(nn.Dropout(.18),nn.Linear(1536,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.2),nn.Linear(192,9*48))
  self.mix=nn.Sequential(nn.Linear(24,48),nn.SiLU(),nn.Linear(48,24))
  self.out=nn.Linear(24,4 if arm!='pair' else 2)
  if arm=='pair':self.partner=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,24))
  self.register_buffer('mu',torch.zeros(1,33,4));self.register_buffer('sd',torch.ones(1,33,4))
  size=4352 if arm=='local' else 2816
  self.register_buffer('mean',torch.zeros(1,size));self.register_buffer('scale',torch.ones(1,size))
 def forward(self,x):
  n=len(x);x=(x.view(-1,self.mean.size(1)).float()-self.mean)/self.scale
  a=self.main(x[:,:1280]).view(-1,33,24);v=x[:,1280:]
  if self.arm=='local':
   u=self.local(v.view(-1,4,768))+self.pos
   att=(a@self.keys(u).transpose(1,2)*.204124).softmax(-1)
   a=a+self.pool(torch.cat([att@self.values(u),self.trend(u.flatten(1)).view(-1,33,8)],-1))
  else:
   z=self.aux(v).view(-1,9,48)
   gate,bias=(self.basis@z).float().chunk(2,-1)
   a=a*(1+.5*gate.tanh())+.35*bias
  if self.arm=='pair':
   a=a.reshape(n,2,33,24);a=a+self.partner(torch.cat([a,a.flip(1)],-1))
  p=self.out(a+self.mix(a)).float()
  if self.arm=='pair':p=p.transpose(1,2).reshape(n,33,4)
  return (p*self.sd+self.mu).reshape(n,33,2,2).transpose(1,2).contiguous()
@torch.inference_mode()
def evaluate(m,x):
 views=[]
 for q,u in enumerate(x):
  y=torch.cat([m(v) for v in u.split(256)])
  views.append(y.flip(1) if q%2 else y)
 return torch.view_as_complex(torch.stack(views).mean(0).contiguous())



