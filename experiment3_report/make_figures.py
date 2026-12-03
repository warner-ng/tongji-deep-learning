from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
p=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,3,figsize=(11,8.0))
for ax,name,blocks,bottleneck in zip(axes,['ResNet-34','ResNet-50','ResNet-101'],[[3,4,6,3],[3,4,6,3],[3,4,23,3]],[False,True,True]):
    ax.set(xlim=(0,1),ylim=(0,11.9));ax.axis('off');ax.set_title(name,fontsize=12,weight='bold')
    stages=['Input: 224 × 224 × 3','7 × 7 conv, 64, stride 2\n3 × 3 max pool, stride 2']
    for i,(n,c,dim) in enumerate(zip(blocks,[64,128,256,512],[56,28,14,7])):
        if bottleneck:
            st=f'Stage {i+1}: Bottleneck × {n}\n1×1 {c} → 3×3 {c} → 1×1 {c*4}\nOutput {dim} × {dim} × {c*4}'
        else: st=f'Stage {i+1}: BasicBlock × {n}\n3×3 {c} → 3×3 {c}\nOutput {dim} × {dim} × {c}'
        stages.append(st)
    stages.append('Global average pooling\nFully connected: 5 classes')
    ys=[10.9,9.45,7.95,6.45,4.95,3.45,1.95]
    for i,(y,label) in enumerate(zip(ys,stages)):
        h=.78 if i in (0,6) else 1.05
        ax.add_patch(Rectangle((.045,y-h/2),.91,h,fill=False,linewidth=.9))
        ax.text(.5,y,label,ha='center',va='center',fontsize=8.3,linespacing=1.3)
        if i<len(ys)-1:
            nxt_h=.78 if i+1==6 else 1.05
            ax.annotate('',xy=(.5,ys[i+1]+nxt_h/2),xytext=(.5,y-h/2),arrowprops={'arrowstyle':'->','lw':.9})
    ax.text(.5,.55,'Each block adds identity / projection\nbefore the final ReLU.',ha='center',va='center',fontsize=8)
fig.tight_layout();fig.savefig(p/'resnet_architectures.pdf');plt.close(fig)

def read(name):
 with (p/f'{name}.csv').open() as f:return list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(9,3.3))
for name,label in [('flower_pretrained','ResNet-34 pretrained'),('flower_scratch','ResNet-34 scratch')]:
 rows=read(name);x=[int(r['epoch']) for r in rows]
 axes[0].plot(x,[float(r['train_loss']) for r in rows],marker='.',label=label)
 axes[1].plot(x,[float(r['val_accuracy'])*100 for r in rows],marker='.',label=label)
with (p.parent/'experiment2_report/full_20_metrics.csv').open() as f: rows=list(csv.DictReader(f))
axes[0].plot([int(r['epoch']) for r in rows],[float(r['train_loss']) for r in rows],label='AlexNet scratch',alpha=.75)
axes[1].plot([int(r['epoch']) for r in rows],[float(r['val_accuracy'])*100 for r in rows],label='AlexNet scratch',alpha=.75)
for ax,y in zip(axes,['Training loss','Validation accuracy (%)']):ax.set(xlabel='Epoch',ylabel=y);ax.grid(alpha=.25);ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(p/'flower_curves.pdf');plt.close(fig)
from matplotlib.patches import FancyArrowPatch
fig,axes=plt.subplots(1,2,figsize=(9,4.5))
for ax,title,lines in zip(axes,['BasicBlock','Bottleneck'],[['3×3 Conv + BN + ReLU','3×3 Conv + BN'],['1×1 Conv + BN + ReLU','3×3 Conv + BN + ReLU','1×1 Conv + BN']]):
 ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off');ax.set_title(title,fontsize=11)
 ax.text(.5,.93,'Input x',ha='center',va='center',fontsize=9)
 ax.annotate('',xy=(.5,.83),xytext=(.5,.90),arrowprops={'arrowstyle':'->','lw':1})
 ys=[.74,.48] if len(lines)==2 else [.76,.57,.38]
 for i,(y,label) in enumerate(zip(ys,lines)):
  ax.add_patch(Rectangle((.23,y-.055),.54,.11,fill=False,lw=.9));ax.text(.5,y,label,ha='center',va='center',fontsize=8)
  dest=ys[i+1]+.055 if i+1<len(ys) else .215
  ax.annotate('',xy=(.5,dest),xytext=(.5,y-.055),arrowprops={'arrowstyle':'->','lw':1})
 ax.plot([.5,.1,.1,.5],[.86,.86,.2,.2],color='black',lw=.9)
 ax.annotate('',xy=(.47,.2),xytext=(.1,.2),arrowprops={'arrowstyle':'->','lw':.9})
 ax.text(.1,.53,'Identity /\n1×1 projection',ha='center',va='center',fontsize=7,bbox={'facecolor':'white','edgecolor':'none','pad':1})
 ax.text(.5,.2,'+',ha='center',va='center',fontsize=13,bbox={'boxstyle':'circle,pad=.18','facecolor':'white','edgecolor':'black','linewidth':.8})
 ax.annotate('',xy=(.5,.08),xytext=(.5,.15),arrowprops={'arrowstyle':'->','lw':1});ax.text(.5,.025,'ReLU',ha='center',fontsize=9)
fig.tight_layout();fig.savefig(p/'residual_blocks.pdf');plt.close(fig)
