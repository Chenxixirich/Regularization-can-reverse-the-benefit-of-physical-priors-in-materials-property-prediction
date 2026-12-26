from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

root=Path(__file__).resolve().parents[1]
source=root/'source_data'
out=root/'figures'
out.mkdir(exist_ok=True)
def load(name):return pd.read_csv(root/'results'/(name+'.csv'))
def save(fig,name,table):
    table.to_csv(source/(name+'.csv'),index=False)
    for extension in ['pdf','png']:
        fig.savefig(out/(name+'.'+extension),dpi=600,facecolor='white')
    plt.close(fig)

def panels(labels,height=3.0):
    fig,axes=plt.subplots(len(labels)//2,2,figsize=(7.1,height),layout='constrained')
    fig.set_constrained_layout_pads(w_pad=.08,h_pad=.1,wspace=.065,hspace=.08)
    for index,(axis,label) in enumerate(zip(axes.flat,labels)):
        axis.set_title(label,loc='left',size=10,pad=8)
        axis.text(-.18,1.055,chr(97+index),transform=axis.transAxes,weight='bold',size=12,color='#162f40')
        axis.tick_params(length=3,width=.7)
    return fig,axes.ravel()

def logaxis(axis,ticks=(.01,.1,1,10,100)):
    axis.set_xscale('log');axis.set_xticks(ticks,[str(tick) for tick in ticks]);axis.minorticks_off();axis.set_xlabel('Ridge penalty')

def zero(axis):axis.axhline(0,color='#687884',lw=.8,zorder=0)
def legend(axis):axis.legend(frameon=False,fontsize=8,handlelength=2.2,borderaxespad=.3)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':9,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.8,'lines.linewidth':1.65,
    'axes.labelsize':9.3,'xtick.labelsize':8.6,'ytick.labelsize':8.6,'mathtext.fontset':'stix'})
blue,red,green,violet,gold,ink='#235A91','#CC5C32','#008574','#8257A7','#D49416','#213E51'
paths=load('ridge_paths')
bulk=paths.query("task=='K' and arm==2").groupby('alpha')[['direct','prior','test']].mean().reset_index()
bulk['direct_rmse']=np.sqrt(bulk.direct);bulk['prior_rmse']=np.sqrt(bulk.prior)
bulk['gain']=bulk.direct_rmse-bulk.prior_rmse
fig,(left,right)=panels(['Bulk modulus across chemical systems','Advantage of residual learning'])
for axis in [left,right]:
    logaxis(axis);axis.axvspan(1.9952623,2.2387211,color='#D0DEE3',zorder=-1)
left.plot(bulk.alpha,bulk.direct_rmse,color=blue,label='Direct')
left.plot(bulk.alpha,bulk.prior_rmse,color=red,ls='--',label='Harmonic residual')
left.set_ylabel('RMSE (GPa)');legend(left);zero(right)
right.plot(bulk.alpha,bulk.gain,c=ink);right.set_ylabel('RMSE reduction (GPa)')
for positive,colour in [(False,violet),(True,green)]:
    right.fill_between(bulk.alpha.to_numpy(),bulk.gain.to_numpy(),0,where=(bulk.gain>0).to_numpy()==positive,color=colour,alpha=.16,interpolate=True)
for penalty,colour in [(.1,violet),(10,green)]:
    value=bulk.gain[np.isclose(bulk.alpha,penalty)].item()
    right.scatter(penalty,value,s=28,c=colour,zorder=5);right.annotate(f'{value:+.2f}',(penalty,value),xytext=(-8,10),textcoords='offset points',ha='center',color=colour,weight='bold')
save(fig,'Fig1',bulk)
two=pd.read_csv(source/'two_modes.csv');fig,(left,right)=panels(['Reallocate the residual energy','Vary the penalty at a fixed prior'])
for name,colour,style in zip(['Low preferred','Equal','High preferred'],[blue,ink,red],['-','--',':']):
    part=two[(two.panel=='a')&(two.learner==name)]
    left.plot(part.share,part.gain-part.gain.iloc[0],label=name,c=colour,ls=style,lw=2)
left.set(xlabel='Fraction of residual energy in mode 6',ylabel='Gain relative to mode 1',xlim=(0,1),ylim=(-.028,.055));legend(left)
part=two[two.panel=='b'];zero(right);right.plot(part.penalty,part.gain,c=green)
critical=part.loc[part.gain.abs().idxmin(),'penalty'];right.scatter(critical,0,s=30,c=violet,zorder=3)
right.annotate(f'Crossing at {critical:.2f}',(critical,0),xytext=(2,.035),arrowprops={'arrowstyle':'->','color':ink})
right.set(xlabel='Ridge penalty',ylabel='Squared-error reduction',xlim=(0,24),ylim=(-.031,.055))
save(fig,'Fig2',two)
fig,axes=panels(['Bulk modulus, harmonic','Bulk modulus, geometric','Shear modulus, arithmetic','After separate tuning'],5.45)
for axis,(task,arm,ticks) in zip(axes,[('K',2,[.5,1,2,3,5]),('K',3,[.05,.1,.2,.5,1]),('G',1,[.01,.03,.1,.2,.5])]):
    part=paths[(paths.task==task)&(paths.arm==arm)].groupby('alpha')[['test','inner','spectrum']].mean()
    logaxis(axis,ticks);zero(axis)
    for field,label,colour,style in [('test','Held out',ink,'-'),('inner','Inner validation',red,'--'),('spectrum','Spectral GCV',blue,':')]:
        axis.plot(part.index,part[field],label=label,c=colour,ls=style,lw=1.8)
    axis.set_xlim(ticks[0],ticks[-1]);axis.set_ylabel('MSE reduction (GPa²)')
    shown=part[(part.index>=ticks[0]*.89)&(part.index<=ticks[-1]*1.12)]
    low,high=shown.min().min(),shown.max().max();pad=.07*(high-low);axis.set_ylim(low-pad,high+pad)
legend(axes[0]);nested=load('nested');nest=nested[nested.task=='K'].pivot(index='fold',columns='arm',values='mse')**.5
for arm,label,colour,mark in zip([0,2],['Direct','Harmonic residual'],[blue,red],['o','s']):
    axes[3].scatter(nest.index+1,nest[arm],label=label,color=colour,marker=mark,s=29,zorder=3)
axes[3].vlines(nest.index+1,nest[0],nest[2],colors='#95A6B1',lw=1);axes[3].set(xticks=range(1,6),xlabel='Held-out fold',ylabel='Bulk modulus RMSE (GPa)',ylim=(min(nest.min())-1,max(nest.max())+6));legend(axes[3])
nested.to_csv(source/'Fig3d.csv',index=False);save(fig,'Fig3',paths)
repeat=load('repeated');fig,(left,right)=panels(['Alternative partitions','Paired gains by partition'])
logaxis(left);zero(left);zero(right)
for seed,part in repeat.groupby('seed'):
    left.plot(part.alpha,part.gain,c=green,alpha=.28,lw=.85)
left.set_ylabel('RMSE reduction (GPa)')
for penalty,colour,shape in [(.1,violet,'o'),(10,green,'s')]:
    part=repeat[np.isclose(repeat.alpha,penalty)]
    right.scatter(range(1,21),part.gain,s=13,marker=shape,c=colour,label=f'Penalty {penalty}')
right.set(xlabel='Partition index',ylabel='RMSE reduction (GPa)',xticks=[1,5,10,15,20],ylim=(-9,14));right.legend(loc='center',frameon=False,fontsize=8,bbox_to_anchor=(.5,.59))
save(fig,'Supplementary_Fig1',repeat)
fig,(left,right)=panels(['Residual amplitude and frequency','Dependence on spectral preference'])
grid=load('grid').query('size==64 and penalty==1 and noise==0')
for mode,colour,marker in zip([1,6,12],[green,gold,violet],['o','s','^']):
    part=grid[(grid.learner=='decay')&(grid['mode']==mode)];left.plot(part.amplitude,part.observed,c=colour,marker=marker,label=f'Mode {mode}',ms=4)
    vals=grid[(grid.amplitude==.4)&(grid['mode']==mode)].set_index('learner').loc[['decay','flat','reverse']]
    right.bar(np.arange(3)+([1,6,12].index(mode)-1)*.23,vals.observed,width=.22,color=colour,label=f'Mode {mode}')
zero(left);zero(right);legend(left);legend(right);left.set(xlabel='Residual root mean square',ylabel='Squared-error reduction');right.set(xticks=[0,1,2],xticklabels=['Low','Equal','High'],xlabel='Preferred frequency',ylabel='Squared-error reduction')
save(fig,'Supplementary_Fig2',grid)
