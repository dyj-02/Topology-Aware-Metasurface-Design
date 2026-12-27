from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import matplotlib.ticker as ticks
import numpy as np
from evaluation.score import get,field
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8.5,'mathtext.fontset':'stix','svg.fonttype':'none','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'legend.frameon':False,'axes.labelpad':3,'xtick.major.pad':2.5,'ytick.major.pad':2.5,'axes.unicode_minus':True,'axes.axisbelow':True})
navy='#163653';blue='#175A93';teal='#00796F';orange='#B8491E';grey='#556879'
def save(f,n):
 for ext in ['png','pdf','svg']:f.savefig(out/f'Figure_{n}.{ext}',dpi=600,facecolor='white')
 plt.close(f)
def txt(x,y,t,fs=8.4,color=navy,weight='normal',ha='center'):
 ax.text(x,y,t,fontsize=fs,va='center',ha=ha,color=color,weight=weight,linespacing=1.27)
def box(x,y,w,h,head,body,c,fill,fs=8.2):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=c,lw=.7))
 txt(x+w/2,y+h*.745,head,8.8,c,'bold')
 txt(x+w/2,y+h*.34,body,fs)
def arrow(x,y,u,v,c=navy,dashed=False):
 ax.add_patch(FancyArrowPatch((x,y),(u,v),mutation_scale=9,color=c,lw=1,linestyle='--' if dashed else '-',arrowstyle='-|>',shrinkA=0,shrinkB=.5))
def line(x,y,u,v,c=navy):
 ax.plot([x,u],[y,v],lw=1,c=c,solid_capstyle='butt')
f=plt.figure(figsize=(159/25.4,91/25.4));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,160),ylim=(0,92));ax.axis('off')
txt(1,87.5,'a   Geometry and spatial representation',10,navy,'bold','left')
box(1,63,43,18,'Strip geometry','20 coordinates\n4 or 5 active strips',blue,'#EDF5FC')
box(58,63,43,18,'Topology','11 descriptors from\ncontacts and gaps',blue,'#EDF5FC')
box(115,63,42,18,'Spatial encoder','Global context and\nlocal spatial features',teal,'#E6F5F2')
arrow(44,72,58,72);arrow(101,72,115,72)
line(22.5,63,22.5,59);line(22.5,59,137,59);arrow(137,59,137,63)
txt(6,51.5,'b   Spectral prediction',10,navy,'bold','left')
ax.add_patch(Rectangle((71,46.5),86,10,fc='#FFF3EA',ec=orange,lw=.8))
txt(115,51.5,'Field maps for training only   ·   1,103 designs',8.5,orange,'bold')
arrow(151,56.5,151,63,orange,True)
line(22.5,59,2,59);line(2,59,2,34);arrow(2,34,6,34)
box(6,23,43,20,'Geometry features','32 × 32, 48 × 48 and\n64 × 64 grids',blue,'#EDF5FC')
box(65,25,46,16,'2–11.5 GHz','20 points\nMultiscale calibration',teal,'#E6F5F2')
box(65,3,46,16,'12–18 GHz','13 points\nFixed spectral ensemble',blue,'#EDF5FC')
line(49,33,57,33);arrow(57,33,65,33);line(57,33,57,8);arrow(57,8,65,8)
line(157,72,159.4,72);line(159.4,72,159.4,44);line(159.4,44,60.5,44);line(60.5,44,60.5,17.5)
arrow(60.5,38,65,38);arrow(60.5,17.5,65,17.5)
box(125,11,34,22,'Complex spectra','$S_x$ and $S_y$\n33 frequencies',navy,'#F1F4F8')
line(111,33,118,33);line(111,11,118,11);line(118,33,118,11);arrow(118,22,125,22)
txt(6,14,'Reflection targets',8.2,orange,'bold','left')
txt(6,8.6,'6,163 training designs',8.2,orange,'normal','left')
arrow(45.5,13,64.8,13,orange,True);ax.plot([45.5,53,53],[14,14,26.8],lw=.9,ls='--',color=orange);arrow(53,26.8,65,26.8,orange,True)
save(f,3)
y,p,a,e,g=get();ff=np.arange(2.,18.01,.5)
f=plt.figure(figsize=(159/25.4,84/25.4))
ax1=f.add_axes([.096,.185,.365,.682]);ax2=f.add_axes([.624,.185,.35,.682])
for ax,tag,title in [(ax1,'a','Complex absolute error'),(ax2,'b','Circular phase error')]:
 ax.text(-.18,1.11,tag,transform=ax.transAxes,weight='bold',fontsize=11)
 ax.set_title(title,fontsize=9.3,fontweight='bold',pad=11,color=navy)
 ax.grid(axis='y',color='#DEE4E8',linewidth=.6)
def err(q):return abs(q-y).mean((0,1))
ax1.plot(ff,err(a),ls='--',color=grey,lw=1.35,label='Reference ensemble')
ax1.plot(ff,err(p),color=blue,lw=1.5,label='Full-band ensemble')
ax1.axvline(12,ymax=.73,lw=.9,color=teal,ls=':');ax1.set(xlim=(2,18),xticks=[2,6,10,14,18],xlabel='Frequency (GHz)',ylabel='Complex MAE',ylim=(0,max(err(a).max(),err(p).max())*1.39))
ax1.legend(loc='upper right',fontsize=7.7,handlelength=1.8,borderaxespad=.15)
ax2.set(xlim=(0,180),ylim=(0,100),xticks=[0,45,90,135,180],xlabel='Absolute phase error (°)',ylabel='Cumulative fraction (%)')
t=np.sort(e.ravel());u=np.arange(1,len(t)+1)/len(t)*100
ax2.plot(t,u,lw=1.5,c=teal)
for q,xx,yy,lab in [(50,39,37,'Median   1.38°'),(95,52,75,'95th percentile   32.63°')]:
 x=np.percentile(t,q);ax2.scatter([x],[q],color=orange,s=13,zorder=5,clip_on=False)
 ax2.annotate(lab,(x,q),xytext=(xx,yy),ha='left',fontsize=7.8,color=navy,arrowprops=dict(arrowstyle='-',lw=.75,color=orange))
save(f,4)
w=field(sys.argv[1]);np.savetxt(out/'field_frequency.csv',w,delimiter=',',header='GHz,spatial_skill,frequency_dependent_skill',comments='')
print('Field score extremes',w[w[:,1].argmin()],w[w[:,1].argmax()],w[w[:,2].argmin()],w[w[:,2].argmax()])
f=plt.figure(figsize=(151/25.4,72/25.4))
for j,(head,c) in enumerate([('Spatial distribution',blue),('Frequency-dependent part',teal)]):
 ax=f.add_axes([.102+j*.489,.195,.375,.65]);ax.text(-.19,1.12,'ab'[j],weight='bold',transform=ax.transAxes,fontsize=11)
 ax.set_title(head,fontsize=9.2,weight='bold',pad=10,color=navy)
 ax.set(xlim=(2,18),xticks=[2,6,10,14,18],xlabel='Frequency (GHz)',ylabel='Field-map skill',ylim=(0,1),yticks=[0,.2,.4,.6,.8,1])
 ax.grid(axis='y',color='#DEE4E8',linewidth=.6)
 ax.plot(ff,w[:,j+1],color=c,lw=1.3,marker=['o','s'][j],ms=2.8,clip_on=False)
save(f,5)
np.savetxt(out/'spectral_errors.csv',np.column_stack([ff,err(a),err(p),e.mean((0,1))]),delimiter=',',header='GHz,reference_complex_MAE,full_complex_MAE,phase_MAE_deg',comments='')

