from tail import *
import calibrate, coupled

def batch(groups):
    z,tr,s=validate()
    y=truth(z)[:,:,-13:]
    torch.backends.cudnn.deterministic=True
    assert sha(D/'dev_features.npy')==read(D/'features.lock')['features']
    for arg in groups:
        names=arg.split('-')
        values=calibrate.data_for(names)
        for mode in ('ridge','sequence','gate'):
            calibrate.run(names,mode,values,y,tr,s,'cuda')
        coef=calibrate.regression(values[tr],y[tr],1.8,True)
        x,base=calibrate.arguments(values,coef,'cuda')
        coupled.fit_pair(names,'global',x,base,coef,y,tr,s,None)
        latent=coupled.reshape_h(torch.as_tensor(np.load(D/'dev_features.npy',mmap_mode='c')[:,:,2816:],device='cuda'))
        coupled.fit_pair(names,'spatial',x,base,coef,y,tr,s,latent)
        del latent,x,base

if __name__=='__main__':
    batch(sys.argv[1:])

