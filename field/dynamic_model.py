from engine import *
class Dynamic(Spatial):
 """Separate broadband and frequency-dependent spatial decoders. No teacher data in forward."""
 def __init__(self):
  super().__init__()
  self.field=nn.Sequential(conv(112,64,1),Block(64))
  self.mean=nn.Conv2d(64,4,1)
  self.change=nn.Sequential(conv(64,64,1),nn.Conv2d(64,132,1))
  self.hint=nn.Sequential(nn.LayerNorm(1280),nn.Dropout(.18),nn.Linear(1280,256),nn.SiLU(),nn.Linear(256,192))
  self.context=nn.Sequential(nn.LayerNorm(1536),nn.Dropout(.16),nn.Linear(1536,256),nn.LayerNorm(256),nn.SiLU())
  self.height=nn.Conv2d(64,16,1)
 def forward(self,x,geom):
  a,b,c,h=self.features(x)
  gamma,beta=self.hint(geom).chunk(2,1)
  c=c*(1+gamma[:,:,None,None]*.35)+beta[:,:,None,None]*.35
  v=self.fuse(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
  u=self.field(torch.cat([a,F.interpolate(v,scale_factor=2)],1))
  p=self.change(u).reshape(-1,4,33,16,16).float()
  fields=self.mean(u).unsqueeze(2)+p-p.mean(2,keepdim=True)
  state=self.context(torch.cat([geom,h],1))
  return fields,self.global_head(state),self.height(v),state

