from model import *
class RegionNet(nn.Module):
 """Frequency-conditioned spatial weights learned only from the encoded geometry."""
 def __init__(self):
  super().__init__()
  self.embed=nn.Linear(32,64)
  self.pos=nn.Parameter(torch.randn(1,64,64)*.035)
  self.blocks=nn.Sequential(Block(),Block(),Block(),nn.LayerNorm(64))
  self.q=nn.Sequential(nn.Dropout(.12),nn.Linear(1280,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.18),nn.Linear(384,33*32))
  self.value=nn.Linear(64,32);self.key=nn.Linear(64,16)
  self.base=nn.Linear(64,33)
  self.mix=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32))
  self.out=nn.Linear(32,4)
  self.register_buffer('mu',torch.zeros(1,33,4));self.register_buffer('sd',torch.ones(1,33,4))
 def read(self,latent,patch):
  h=self.blocks(self.embed(patch.reshape(-1,64,32))+self.pos)
  query=self.q(latent.flatten(1)).reshape(-1,33,32)
  logits=(self.base(h).transpose(1,2)+query[:,:,:16]@self.key(h).transpose(1,2)*.25).float()
  spatial=torch.softmax(logits,-1)
  v=spatial@self.value(h)
  q=query+self.mix(torch.cat([query,v],-1))
  p=(self.out(q)*self.sd+self.mu).reshape(-1,33,2,2).transpose(1,2).contiguous()
  return p,logits
 def forward(self,latent,patch):
  return self.read(latent,patch)[0]
