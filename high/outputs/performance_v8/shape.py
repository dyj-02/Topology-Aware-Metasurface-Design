"""Periodic directional Chebyshev moments of the metal mask. No fields or response inputs."""
from pathlib import Path
import torch, numpy as np, time, json, hashlib,sys
O=Path(__file__).resolve().parent
torch.set_num_threads(3)
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
def mask(g,n,hist,aa,device):
 r=torch.tensor(g,dtype=torch.float32,device=device).reshape(-1,5,2,2)
 a=r[:,:,0];d=r[:,:,1]-a;length=d.norm(dim=2)
 edge=((d==0)&(a.abs()==4.5)).any(2)
 h=(5.25+.75*edge.float()) if hist else torch.full_like(length,4.5)
 grid=(torch.arange(n*aa,device=device)+.5)*(12/(n*aa))-6
 y,x=torch.meshgrid(grid,grid,indexing='ij')
 def b(v):return v[:,:,None,None]
 delta=(x-b(a[:,:,0]))*b(d[:,:,1])-(y-b(a[:,:,1]))*b(d[:,:,0])
 inds=(delta.abs()<=.75*b(length))&(b(length)>0)&(torch.maximum(x.abs(),y.abs())<=b(h))
 m=inds.any(1).float()
 return torch.nn.functional.avg_pool2d(m[:,None],aa)[:,0] if aa>1 else m
