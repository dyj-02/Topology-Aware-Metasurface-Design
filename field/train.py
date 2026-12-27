from pathlib import Path
import os,sys,json,time
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from engine import *
from dynamic_model import Dynamic
torch.set_num_threads(3)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.deterministic=True
def run():
 B=Path(sys.argv[2])
 B.mkdir(exist_ok=True,parents=True)
 def write(name,data):(B/name).write_text(json.dumps(data,indent=2),encoding='utf8')
 z=dict(np.load(sys.argv[1],allow_pickle=False))
 assert len(z['gene'])==1103 and z['active'].sum()==905
 if '--check' in sys.argv:
  m=Dynamic().cpu().eval()
  x=build_input(z['gene'][:4])
  with torch.inference_mode():p,r,height,_=m(x,torch.tensor(z['latent'][0,:4]))
  assert p.shape==z['maps'][:4].shape and r.shape==z['scalars'][:4].shape and height.shape==z['height'][:4].shape
  print('Field training batch verified on CPU',p.shape,r.shape,height.shape);return
 h=torch.tensor(z['height'],device='cuda');mask=torch.tensor(z['active'],device='cuda')
 x=build_input(z['gene']).cuda()
 y=torch.tensor(z['maps'],device='cuda').clamp(-5,5);s=torch.tensor(z['scalars'],device='cuda').clamp(-4,4)
 lat=torch.tensor(z['latent'],device='cuda')
 seeds=[73,311,903];roles=['dynamic','depth']
 write('dynamic_plan.json',dict(seeds=seeds,arm=roles,designs=len(x),training='48 epochs, geometry embedding from stored response encoders plus dedicated spatial network, distinct mean and dynamic heads, spatial change loss and adjacent-frequency differences. Add matched 3-layer loss only in depth arm.',primary='frequency-dependent centered log-intensity skill. Use the separate field-score command for the 273 archived evaluation records. Frozen encoders may have seen validation scores.',field_inputs=False))
 for seed in seeds:
  for arm in roles:
   path=B/f'{arm}_{seed}.pt'
   if path.exists():continue
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);m=Dynamic().cuda().to(memory_format=torch.channels_last)
   opt=torch.optim.AdamW(m.parameters(),lr=.0016,weight_decay=.015,fused=True)
   ep=48;sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0016,total_steps=ep*13,pct_start=.12)
   start=time.time();hist=[];rs=np.random.default_rng(181+seed)
   for j in range(ep):
    m.train();losses=[]
    for b in torch.tensor_split(torch.randperm(len(x),device='cuda'),13):
     q=int(rs.integers(8));target=turn(y[b],q);img=turn(x[b],q).contiguous(memory_format=torch.channels_last)
     with torch.autocast('cuda',dtype=torch.bfloat16):p,r,height,_=m(img,lat[q,b])
     err=p.float()-target
     spatial=err.mean(2).square().mean()
     dyn=(err-err.mean(2,keepdim=True)).square().mean()
     diff=err.diff(dim=2).square().mean()
     scalar=F.smooth_l1_loss(r.float(),s[b],beta=.65)
     change=F.kl_div((r.float()[:,:32]*1.4).log_softmax(1),(s[b,:32]*1.4).softmax(1),reduction='batchmean')
     extra=F.smooth_l1_loss(height.float(),turn(h[b],q),reduction='none',beta=.7).mean((1,2,3))
     aux=(extra*mask[b]).sum()/mask[b].sum().clamp_min(1)
     loss=.55*spatial+1.4*dyn+.3*diff+.27*scalar+.045*change+(.16 if arm=='depth' else 0.)*aux
     opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();sched.step()
     losses.append(torch.stack([spatial.detach(),dyn.detach(),scalar.detach(),aux.detach()]))
    if j%12==0 or j==ep-1:
     log=[j+1,*torch.stack(losses).mean(0).tolist()];hist.append(log);print(arm,seed,log,round(time.time()-start,1),flush=True)
   assert np.isfinite(hist).all()
   torch.save(dict(model={k:v.cpu() for k,v in m.state_dict().items()},history=hist,seed=seed,role=arm),path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
 print('dynamic training complete',flush=True)
if __name__=='__main__':run()
