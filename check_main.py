from pathlib import Path
from zipfile import ZipFile
import json,csv,numpy as np
out=Path(__file__).resolve().parent
z=ZipFile(out/'main.zip')
plan=json.loads(z.read('plan.json'))
seeds=[11,23,37]
groups={}
for p in plan['test']:groups.setdefault((plan['test_regions'][p],tuple(plan['test_blocks'][p])),[]).append(p)
keys=list(groups);assert len(keys)==30
idx={p:i for i,k in enumerate(keys) for p in groups[k]}
g=[idx[p] for p in plan['test']]
rng=np.random.default_rng(11023)
w=np.ones((2001,30))
for r in sorted(set(k[0] for k in keys)):
 q=[i for i,k in enumerate(keys) if k[0]==r];w[1:,q]=rng.multinomial(len(q),np.repeat(1/len(q),len(q)),size=2000)
def scores(m,t):
 st=np.asarray(m['patch_stats'],float);assert st.shape[0]==581
 b=np.zeros((30,*st.shape[1:]));np.add.at(b,g,st)
 v=(w@b.reshape(30,-1)).reshape(2001,*st.shape[1:])
 if t=='reg':return -np.sqrt(v[:,0]/v[:,1])
 if t=='seg':return v[:,0]/np.maximum(1,v.sum(1))
 return (2*v[:,0]/np.maximum(1,v.sum(1)+v[:,0])).mean(1)

data={};audit=list(csv.DictReader(open(out/'main_180.csv')))
for r in audit:
 m=json.loads(z.read(r['source']+'metrics.json'))
 e,t,s,b,d=m['run']
 assert m['test']==plan['test'] and m['steps']==12000
 data[t,s,b,d]=scores(m,t)
assert len(data)==180
def mat(t,b,d):return np.stack([data[t,s,b,d.format(s=s)] for s in seeds])*(1 if t=='reg' else 100)
def mean(t,b,d):return mat(t,b,d)[:,0].mean()*(-1 if t=='reg' else 1)
pairs=[]
def add(t,b,k,a):
 x=a.mean(0);lo,hi=np.percentile(x[1:],[2.5,97.5])
 pairs.append(dict(task=t,product=b,contrast=k,unit='coverage' if t=='reg' else 'pp',estimate=x[0],lower=lo,upper=hi,seed_sd=a[:,0].std(ddof=1)))
for t in ['reg','cls','seg']:
 for d in ['R','S0','S10']:
  print(t,d,[(b,round(mean(t,b,d),5),[int(r['best_step']) for r in audit if r['task']==t and r['arm']==b and r['split']==d]) for b in (['B','A','T','BA','BT'] if d=='S10' else 'BAT')])
 for b in 'AT':
  def gain(d):return mat(t,b,d)-mat(t,'B',d)
  sub=gain('S10');aug=mat(t,'B'+b,'S10')-mat(t,'B','S10')
  add(t,b,'sub',sub);add(t,b,'aug',aug);add(t,b,'fusion_vs_alone',aug-sub)
  for d,o in [('S0','R'),('S10','S0'),('S10','R')]:add(t,b,d+'-'+o,gain(d)-gain(o))
  for n in [10,25,50]:
   if n==20 and t=='seg':continue
   u=gain('S10_'+str(n)+'_{s}');add(t,b,str(n),u);add(t,b,str(n)+'-100',u-sub)

ref=list(csv.DictReader(open(out/'paper_contrasts.csv')))
assert len(ref)==len(pairs)
for x,y in zip(ref,pairs):
 for k in ('task','product','contrast'):assert x[k]==y[k]
 for k in ('estimate','lower','upper'):assert abs(float(x[k])-y[k])<1e-10
print(len(ref),'contrasts verified')
