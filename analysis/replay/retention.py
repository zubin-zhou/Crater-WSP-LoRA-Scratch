"""Regenerate Figure 4 from the diameter and transition tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import numpy as np, csv,sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
d=Path(__file__).resolve().parent
s=Path(sys.argv[1]);out=Path(sys.argv[2])
def rows(name):
 with (s/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
mat=next(x for x in rows('transitions') if [x[k] for k in ('cut','model','region','contrast','group')]==['20','d3','east','A-M','upper'])
B={(x['region'],x['cut'],x['model']):[float(x[a]) for a in ['default','minimum','maximum']]for x in rows('bounds') if x['contrast']=='A-M'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.linewidth':.45,'text.color':'#192D3B','axes.labelcolor':'#192D3B','ytick.color':'#192D3B','xtick.color':'#192D3B'})
fig=plt.figure(figsize=(7.02,1.56))
ink='#192D3B';teal='#00685F';verm='#A74115';grid='#CBD3D7'
def text(x,y,t,bold=False,size=8,ha='left',color=ink):
 fig.text(x,y,t,ha=ha,va='center',fontweight='bold'if bold else 'normal',fontsize=size,color=color)
text(.001,.942,'(a)  Large craters per list',True,9)
text(.432,.942,'(b)  LoRA minus mean WSE, all sizes (pp)',True,9)
left=.109;step=.097;ht=.173;cy=.652
for j,name in enumerate(['Miss','Wrong','Correct']):
 text(left+(j+.5)*step,.804,name,True,7.65,'center')
 text(left-.013,cy-j*ht,name,True,7.65,'right')
for i,u in enumerate('UXC'):
 for j,v in enumerate('UXC'):
  key=u+v;gain=j==2 and i!=2;loss=i==2 and j!=2
  bg='#D9EEE9'if gain else '#FBE4D7'if loss else '#EFF2F4'
  color=teal if gain else verm if loss else ink
  cx=left+j*step;yy=cy-i*ht
  fig.add_artist(Rectangle((cx,yy-.5*ht),step,ht,edgecolor='white',facecolor=bg,lw=1.1,transform=fig.transFigure))
  text(cx+.5*step,yy,'%.2f'%float(mat[key]),gain or loss,8.8,'center',color)
text(.002,.114,'Into correct',True,7.6,color=teal);text(.155,.114,'Out of correct',True,7.6,color=verm)
ax=fig.add_axes([.59,.17,.398,.548])
xlo=-2;xhi=13
ax.set_xlim(xlo,xhi);ax.set_ylim(-.5,5.5)
ax.set_xticks([0,3,6,9,12]);ax.tick_params(axis='x',labelsize=7.5,length=0,pad=3.0)
ax.set_yticks([])
for spine in ax.spines.values():spine.set_visible(False)
for tick in [0,3,6,9,12]:ax.axvline(tick,lw=.88 if tick==0 else .4,color=ink if tick==0 else grid,zorder=0)
ax.axhline(2.5,lw=.6,color=grid)
text(.555,.805,'Cut (km)',True,7.5,'center')
for code,label,col,mark,xx in [('momo','MOMO',verm,'s',.65),('d3','DINOv3',teal,'o',.82)]:
 ax.plot(xx,.805,marker=mark,markersize=4.2,transform=fig.transFigure,color=col,clip_on=False)
 text(xx+.014,.805,label,True,7.8,color=col)
outrows=[]
for i,r in enumerate(['west','east']):
 text(.433,.17+(.75-.5*i)*.548,r.title(),True,7.9)
 for j,cut in enumerate(['14.14','20','28.28']):
  y=5-3*i-j
  text(.555,.17+(y+.5)/6*.548,cut,cut=='20',7.7,'center')
  for key,clr,mark in [('momo',verm,'s'),('d3',teal,'o')]:
   mid,lo,hi=B[r,cut,key]
   ax.plot([lo,hi],[y,y],color=clr,lw=1.45,solid_capstyle='butt')
   ax.plot([mid],[y],color=clr,marker=mark,markersize=4)
   outrows.append([r,cut,key,mid,lo,hi])
fig.savefig(out,metadata={'Creator':'AI4PS','CreationDate':None})
plt.close(fig)
assert abs(sum(float(mat[k+l]) for k in 'UXC'for l in 'UXC')-31)<1e-9
print('checked',len(outrows),'intervals')
