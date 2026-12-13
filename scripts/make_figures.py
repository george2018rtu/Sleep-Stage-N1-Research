from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
out=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','axes.labelcolor':'#20252a','xtick.color':'#20252a','ytick.color':'#20252a'})
#Figure 2
current_n1 = np.array([0.34274163360035936, 0.31346195534359417])
temporal_n1 = np.array([0.39434908096612487, 0.36647493837304845])
x2 = np.arange(2)
width = 0.30
fig, ax = plt.subplots(figsize=(7.2, 4.4))
a = ax.bar(x2-width/2, current_n1, width, label='Current-epoch RF (22 features)',
           color='#a8b4bf', edgecolor='#4a5968', linewidth=.5, zorder=3)
b = ax.bar(x2+width/2, temporal_n1, width, label='Temporal RF (68 features)',
           color='#176879', edgecolor='#104653', linewidth=.5, zorder=3)
for bars in (a, b):
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, value+.008, f'{value:.4f}',
                ha='center', va='bottom', fontsize=10, color='#20252a')
ax.set_xticks(x2, ['Development\n(n = 50 participants)', 'Confirmation\n(n = 20 participants)'])
ax.set_xlim(-.55, 1.55)
ax.set_ylim(0, .46)
ax.set_ylabel('Pooled N1 F1 score')
ax.yaxis.set_major_locator(MultipleLocator(.1))
ax.grid(axis='y', color='#d8dee3', linewidth=.6)
ax.set_axisbelow(True)
fig.legend(loc='upper center', bbox_to_anchor=(.5,.985), ncol=2,
           frameon=False, fontsize=9)
fig.subplots_adjust(left=.12, right=.98, bottom=.25, top=.86)
gains = temporal_n1-current_n1
fig.text(.55, .055, f'Absolute N1 F1 gains: +{gains[0]:.4f} (development), +{gains[1]:.4f} (confirmation).\n'
         'Bars show pooled epoch-level F1, not participant-level bootstrap estimates.',
         ha='center', va='bottom', fontsize=8, color='#4a5968')
for ext in ('png','svg'):
    fig.savefig(out/f'figure_2_n1_f1_comparison.{ext}', dpi=600, bbox_inches='tight', pad_inches=.08)
plt.close(fig)


#Figure 5
stages=['W','N1','N2','N3','REM']
cohorts=[('A  Development (n = 50)',[.945455,.342742,.782609,.738356,.672490],[.953046,.394349,.802217,.749716,.732637]),('B  Confirmation (n = 20)',[.961900,.313462,.792156,.764594,.646035],[.966428,.366475,.810922,.768433,.720993])]
fig,axs=plt.subplots(1,2,figsize=(8.6,3.6),sharey=True)
x=np.arange(5); w=.34
for ax,(title,a,b) in zip(axs,cohorts):
    ax.bar(x-w/2,a,w,label='Current-epoch RF',color='#a8b4bf',edgecolor='#4a5968',linewidth=.5)
    ax.bar(x+w/2,b,w,label='Temporal RF',color='#176879',edgecolor='#104653',linewidth=.5)
    ax.set_title(title,loc='left',fontsize=11,fontweight='bold',pad=10)
    ax.set_xticks(x,stages);ax.set_ylim(0,1.04);ax.yaxis.set_major_locator(MultipleLocator(.2));ax.grid(axis='y',color='#d8dee3',linewidth=.6);ax.set_axisbelow(True);ax.set_xlabel('Sleep stage')
    for i,(aa,bb) in enumerate(zip(a,b)):
        ax.text(i, max(aa,bb)+.022,f'+{bb-aa:.3f}',ha='center',va='bottom',fontsize=8,color='#104653')
axs[0].set_ylabel('Pooled F1 score')
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.995),ncol=2,frameon=False)
fig.subplots_adjust(left=.08,right=.99,bottom=.17,top=.79,wspace=.14)
for ext in ('png','svg'):fig.savefig(out/f'figure_5_per_stage_f1.{ext}',dpi=600,bbox_inches='tight',pad_inches=.08)
plt.close(fig)

#Figure 3
seeds=np.arange(42,52); vals=np.array([.32842105263157895,.3273963730569948,.32518357137093523,.3281313172151694,.3280019485264269,.32529145077720206,.3277548710485892,.32009099033227717,.32663316582914576,.3258827340459994]);aligned=.39434908096612487;current=.34274163360035936
fig,ax=plt.subplots(figsize=(7.2,3.8));ax.scatter(seeds,vals,s=38,color='#52697c',edgecolor='white',linewidth=.5,zorder=4,label='Randomized predecessor RF')
ax.axhline(aligned,color='#176879',linewidth=1.8,label='Aligned temporal RF');ax.axhline(current,color='#6f7479',linestyle='--',linewidth=1.5,label='Current-epoch RF');ax.axhline(vals.mean(),color='#52697c',linestyle=':',linewidth=1.5,label='Randomized mean')
ax.set_xlim(41.5,51.5);ax.set_ylim(.31,.408);ax.set_xticks(seeds);ax.set_xlabel('Randomization seed');ax.set_ylabel('Pooled N1 F1');ax.yaxis.set_major_locator(MultipleLocator(.02));ax.grid(axis='y',color='#d8dee3',linewidth=.6);ax.set_axisbelow(True)
ax.text(51.25,aligned+.003,'0.3943',ha='right',va='bottom',color='#176879',fontsize=9);ax.text(51.25,current+.002,'0.3427',ha='right',va='bottom',color='#555b60',fontsize=9);ax.text(51.25,vals.mean()-.005,'Mean 0.3263',ha='right',va='top',color='#52697c',fontsize=9)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.24),ncol=2,frameon=False,fontsize=9)
fig.subplots_adjust(left=.12,right=.98,bottom=.16,top=.79)
for ext in ('png','svg'):fig.savefig(out/f'figure_3_randomized_seeds.{ext}',dpi=600,bbox_inches='tight',pad_inches=.08)
plt.close(fig)

#Figure 4
labels=['Randomized predecessors (10-seed mean)','Current-epoch RF','Causal majority vote','Prior-corrected causal HMM','Centered physiological-context RF','Causal physiological-context RF']
values=[vals.mean(),current,.3506,.3625,.3832,aligned]
y=np.arange(len(labels))
fig,ax=plt.subplots(figsize=(8.2,4.0))
colors=['#a8b4bf','#a8b4bf','#a8b4bf','#a8b4bf','#a8b4bf','#176879']
ax.barh(y,values,color=colors,edgecolor='#4a5968',linewidth=.6,height=.62,zorder=3)
ax.errorbar(values[0],0,xerr=[[values[0]-vals.min()],[vals.max()-values[0]]],fmt='none',ecolor='#243746',elinewidth=1.3,capsize=4,zorder=4)
for i,v in enumerate(values):
    ax.text((vals.max() if i==0 else v)+.009,i,f'{v:.4f}',va='center',fontsize=10,color='#20252a',fontweight='bold' if i==5 else 'normal')
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,.45);ax.set_xlabel('Pooled N1 F1 score');ax.xaxis.set_major_locator(MultipleLocator(.1));ax.grid(axis='x',color='#d8dee3',linewidth=.6);ax.set_axisbelow(True)
ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
fig.subplots_adjust(left=.44,right=.98,bottom=.18,top=.96)
fig.text(.44,.025,'Randomized control: whiskers indicate the observed min–max across seeds.',fontsize=8,color='#4a5968')
for ext in ('png','svg'):fig.savefig(out/f'figure_4_exploratory_controls.{ext}',dpi=600,bbox_inches='tight',pad_inches=.1)
plt.close(fig)
