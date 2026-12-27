"""Jointly train every geometric encoder. No pretrained response activations."""
from model import *
from geometry import rotate_gene,strip_tokens,canonical_physical_features,rotate_topology_features
def descriptors(gene,top,q):
 raw=np.array(gene,dtype='f')
 if q>=4:raw[:,::2]*=-1
 t,a=strip_tokens(rotate_gene(raw,q),9)
 return np.concatenate([canonical_physical_features(t,a),rotate_topology_features(top,q)],1).astype('f')
class Direct(nn.Module):
 def __init__(self):
  super().__init__()
  self.embed=nn.Linear(32,80)
  self.pos=nn.Parameter(torch.randn(1,64,80)*.035)
  self.conv=nn.Sequential(nn.Conv2d(80,96,3,padding=1),nn.GroupNorm(8,96),nn.SiLU(),nn.Conv2d(96,96,3,padding=1),nn.GroupNorm(8,96),nn.SiLU())
  self.branch=nn.Sequential(nn.Linear(80,192),nn.SiLU(),nn.LayerNorm(192),nn.Linear(192,192),nn.SiLU())
  self.global_proj=nn.Linear(192,96)
  self.merge=nn.Sequential(nn.Conv2d(96,128,3,padding=1),nn.GroupNorm(8,128),nn.SiLU(),nn.Conv2d(128,128,3,padding=1),nn.GroupNorm(8,128),nn.SiLU())
  self.squeeze=nn.Sequential(nn.Conv2d(128,32,1),nn.SiLU())
  self.shared=nn.Sequential(nn.Linear(2240,512),nn.SiLU(),nn.Dropout(.12),nn.Linear(512,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.12),nn.Linear(384,33*16))
  self.out=nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,4))
  self.register_buffer('mean',torch.zeros(1,33,4));self.register_buffer('sd',torch.ones(1,33,4))
  self.register_buffer('dm',torch.zeros(80));self.register_buffer('ds',torch.ones(80))
 def read(self,det,g):
  h=self.branch((det-self.dm)/self.ds)
  v=(self.embed(g.reshape(-1,64,32))+self.pos).reshape(-1,8,8,80).permute(0,3,1,2)
  a=self.conv(v)+self.global_proj(h)[:,:,None,None]
  b=self.merge(a);z=self.squeeze(b).flatten(1)
  y=self.shared(torch.cat([z,h],1)).reshape(-1,33,16)
  return (self.out(y)*self.sd+self.mean).reshape(-1,33,2,2).transpose(1,2).contiguous(),b.permute(0,2,3,1).reshape(-1,64,128)
 def forward(self,det,g):return self.read(det,g)[0]
