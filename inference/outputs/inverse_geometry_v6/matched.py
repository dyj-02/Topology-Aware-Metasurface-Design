from filterbank import *
def context(g,device):
 # Compare the same network, parameter counts and minibatches. Each 16x16 quadrant contains three channels.
 m=mask(g,32,True,3,device)
 v=mask(g,32,False,3,device)
 h=torch.stack([m,v,F.max_pool2d(m[:,None],3,1,1)[:,0]-m],1)
 out=[]
 for q in range(8):
  a=torch.rot90(h.flip(-1) if q>=4 else h,-(q%4),(-2,-1))
  out.append(a.reshape(len(g),3,2,16,2,16).permute(0,2,4,1,3,5).reshape(len(g),3072))
 return torch.stack(out).half()
if __name__=='__main__':
 z,b=dev();y=truth(z);g=z['gene']
 H=torch.cat([context(g[i:i+96],'cuda') for i in range(0,len(g),96)],1)
 x=torch.tensor(tokens({k:np.load(O/(k+'.npy')) for k in ['edge','dense','multi']}),device='cuda')
 for a in [23,311,903]:runnet(x,y,z,b,'matched',a,H)

