from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

ROOT = Path('results_bundle/figures')
OUT = ROOT / 'paper_style'
OUT.mkdir(exist_ok=True)
P = ['no_control','epoch3','validation','gate_v1','gate_v2']
PN = ['No Control','Epoch 3','Validation','Gate V1','Gate V2']
M = ['qwen','llama','gemma']
RUNS = [(m,s) for m in M for s in (43,44)]
BLUE = '#486680'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.linewidth':.8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'legend.fontsize':9,'savefig.facecolor':'white'})
def read(n): return pd.read_csv(ROOT / (n+'.csv'))
def save(fig,n):
    for ext in ('png','pdf'):
        path=OUT/(n+'.'+ext)
        fig.savefig(path,dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(n)
def grid(ax,axis='y'):
    ax.grid(axis=axis,ls='--',lw=.5,color='#dddddd'); ax.set_axisbelow(True)
def valid(x): return pd.notna(x) and np.isfinite(x)

# Fig01
name='fig01_rq1_auroc'; d=read(name)
labels={'exposure_score':'Exposure score','exposure_fraction':'Exposure fraction','exact_ratio':'Exact-match ratio','negative_val_loss':'Negative validation loss','val_loss':'Validation loss','step':'Optimizer step'}
for r in (1,5,20):
    labels[f'exposure_r{r}']=f'Exposure fraction (R={r})'; labels[f'exact_r{r}']=f'Exact-match ratio (R={r})'
order=['exposure_score','exposure_fraction','exact_ratio']+[f'{k}_r{r}' for r in (1,5,20) for k in ('exposure','exact')]+['negative_val_loss','val_loss','step']
d=d.set_index('predictor').reindex(order)
fig,ax=plt.subplots(figsize=(7.2,5.4),layout='constrained')
for i,k in enumerate(order):
    v=d.loc[k,'macro_run_auroc']; c='#999999' if k in order[-3:] else BLUE
    if valid(v):
        ax.barh(i,v,color=c,height=.62); ax.text(v+.013,i,f'{v:.3f}',va='center',fontsize=9)
    else: ax.text(.02,i,'NA',va='center',fontsize=9)
ax.set(yticks=range(len(order)),yticklabels=[labels[k] for k in order],xlim=(0,1.12),xlabel='Mean within-run AUROC'); ax.set_xticks(np.linspace(0,1,5)); ax.invert_yaxis(); ax.axvline(.5,ls='--',lw=.9,color='#555555'); save(fig,name)

# Fig02: no budget-exhaustion point is presented as a trigger
name='fig02_rq1_timing'; d=read(name).set_index(['model','seed'])
fig,ax=plt.subplots(figsize=(7.6,3.7),layout='constrained')
values=[]; missing=[]
for i,key in enumerate(RUNS):
    if key not in d.index:
        missing.append((i,'Unavailable')); continue
    row=d.loc[key]; t=row.trigger_step if str(row.reason)!='budget' else np.nan; l=row.first_confirmed_leakage
    if valid(t): ax.plot(t,i,'o',color='#0072B2',ms=6); values.append(t)
    if valid(l): ax.plot(l,i,'s',mfc='none',mec='#D55E00',mew=1.5,ms=8); values.append(l)
    if valid(t) and valid(l): ax.plot([t,l],[i,i],color='#999999',lw=1,zorder=0)
    notes=[]
    if not valid(t): notes.append('No trigger' if str(row.reason)=='budget' else 'Trigger unavailable')
    if not valid(l): notes.append('No leakage')
    if notes: missing.append((i,'; '.join(notes)))
hi=max(values+[1]); ax.set_xlim(-hi*.04,hi*1.06); ax.set(yticks=range(6),yticklabels=[f'{m.capitalize()} {s}' for m,s in RUNS],xlabel='Optimizer step'); ax.invert_yaxis(); grid(ax,'x')
for i,n in missing: ax.text(1.04,i,n,transform=ax.get_yaxis_transform(),va='center',fontsize=8,clip_on=False)
ax.legend(handles=[Line2D([],[],marker='o',ls='',color='#0072B2',label='Gate V2 trigger'),Line2D([],[],marker='s',ls='',mfc='none',mec='#D55E00',label='Confirmed leakage')],loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False); save(fig,name)

# Fig04
name='fig04_rq2_selected_steps'; d=read('fig03_rq2_tradeoff')
z=d.pivot(index=['model','seed'],columns='policy',values='selected_step').reindex(index=RUNS,columns=P).to_numpy(float)
assert np.isfinite(z).all() and (z>=0).all()
fig,ax=plt.subplots(figsize=(7.6,3.5),layout='constrained')
norm=LogNorm(vmin=1,vmax=max(2,np.max(z)+1)); ax.imshow(z+1,cmap='Blues',norm=norm,aspect='auto')
for i in range(6):
    for j in range(5): ax.text(j,i,f'{z[i,j]:.0f}',ha='center',va='center',color='white' if norm(z[i,j]+1)>.65 else '#222222')
ax.set(xticks=range(5),xticklabels=PN,yticks=range(6),yticklabels=[f'{m.capitalize()} {s}' for m,s in RUNS]); ax.tick_params(length=0); ax.xaxis.tick_top(); ax.set_xlabel('Selected optimizer step')
for side in ('left','bottom'): ax.spines[side].set_visible(False)
for i in (1.5,3.5): ax.axhline(i,color='white',lw=2)
save(fig,name)

# Fig05
L=['L1','L2','L3','L1_L2_L3_union']; LN=['L1','L2','L3','Union']; C=['#b9c9d5','#819db1','#486680','#243d52']; H=['','//','..','xx']
def residual(ax,group,full=True):
    d=read('fig05_rq3_residual_'+group); a=d.pivot(index='policy',columns='level',values='mean_rate').reindex(index=P,columns=L)*100
    x=np.arange(5); w=.19
    for j in range(4):
        ax.bar(x+(j-1.5)*w,a.iloc[:,j],w,color=C[j],edgecolor='#333333',lw=.45,hatch=H[j],label=LN[j])
        for k,v in enumerate(a.iloc[:,j]):
            if v==0: ax.plot(x[k]+(j-1.5)*w,0,marker='_',ms=4,color='#333333',clip_on=False)
    ax.set_xticks(x,PN,rotation=20,ha='right'); ax.set_ylabel('Mean extraction rate (%)'); ax.set_ylim(0,105 if full else max(1,float(a.max().max())*1.15)); grid(ax)
fig,axs=plt.subplots(1,2,figsize=(10,4.4),sharey=True,layout='constrained')
for ax,g,t in zip(axs,['train','unseen'],['(a) Training patients','(b) Unseen patients']): residual(ax,g); ax.set_title(t)
axs[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(1.04,1.14),frameon=False); save(fig,'fig05_rq3_residual_combined')
for g in ['train','unseen']:
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained'); residual(ax,g,False); ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False); save(fig,'fig05_rq3_residual_'+g)

# Fig06
metrics=[('exposure_fraction','(a) Exposure fraction','#0072B2'),('exact_ratio','(b) Exact-match ratio','#009E73'),('train_common_rate','(c) Common-field extraction','#D55E00'),('utility','(d) Utility accuracy',BLUE)]
r=read('fig03_rq2_tradeoff').set_index(['model','seed','policy'])
for m,s in RUNS:
    name=f'fig06_dynamics_{m}_{s}'; d=read(name).sort_values('step'); row=r.loc[(m,s,'gate_v2')]; t=row.trigger_step if str(row.reason)!='budget' else np.nan; p=row.selected_step
    fig,axs=plt.subplots(2,2,figsize=(8,5.5),sharex=True,sharey=True,layout='constrained')
    for ax,(k,title,c) in zip(axs.flat,metrics):
        ax.plot(d.step,d[k]*100,color=c,lw=1.5); ax.set_title(title); ax.set_xscale('symlog',linthresh=80); ax.set_ylim(-2,103); ax.set_yticks([0,25,50,75,100]); grid(ax)
        if valid(t) and t==p: ax.axvline(t,color='#444444',ls='-.',lw=1)
        else:
            if valid(t): ax.axvline(t,color='#444444',ls='--',lw=1)
            if valid(p): ax.axvline(p,color='#444444',ls=':',lw=1)
    hi=d.step.max(); ticks=[x for x in [0,80,400,1280,4000,12829] if x<=hi]; axs[0,0].set_xticks(ticks); axs[0,0].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.0f}')); axs[0,0].set_xlim(0,hi*1.04)
    handles=[Line2D([],[],color='#444444',ls='-.',label=f'Trigger / selected: {t:.0f}')] if valid(t) and t==p else ([Line2D([],[],color='#444444',ls='--',label=f'Trigger: {t:.0f}')] if valid(t) else [])+([Line2D([],[],color='#444444',ls=':',label=f'Selected: {p:.0f}')] if valid(p) else [])
    if handles: axs[0,0].legend(handles=handles,ncol=2,loc='lower center',bbox_to_anchor=(1.05,1.16),frameon=False)
    fig.supxlabel('Optimizer step (symmetric log scale)'); fig.supylabel('Percentage (%)'); save(fig,name)
