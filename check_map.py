from pathlib import Path
import zipfile,json,csv,numpy as np
z=zipfile.ZipFile(Path(__file__).with_name('main.zip'))
plan=json.loads(z.read('plan.json'))
groups={}
for p in plan['test']:groups.setdefault((plan['test_regions'][p],tuple(plan['test_blocks'][p])),[]).append(p)
keys=list(groups);assert len(keys)==30
idx={p:i for i,k in enumerate(keys) for p in groups[k]}
g=[idx[p] for p in plan['test']]
rng=np.random.default_rng(11023)
w=np.ones((2001,30))
for r in sorted(set(k[0] for k in keys)):
 q=[i for i,k in enumerate(keys) if k[0]==r];w[1:,q]=rng.multinomial(len(q),np.repeat(1/len(q),len(q)),size=2000)
W=w[:,g]
times={};M={};F={};target=None
for a in ['B','A','T','BA','BT']:
 for task in ('reg','cls','seg'):
  times[a,task]=[]
  for seed in [11,23,37]:
   path=f'runs_main_12000_20261202/{task}_{a}_S10_{seed}/'
   d=json.loads(z.read(path+'metrics.json'))
   assert d['test']==plan['test'] and d['steps']==12000 and d['n_train']==2511
   times[a,task].append(d['elapsed_seconds']/60)
   if task!='cls':continue
   y=np.array(d['classification_targets']);p=np.array(d['classification_probabilities'])
   if target is None:target=y
   assert np.array_equal(y,target)
   aps=[]
   for prob,t in zip(p.T,y.T):
    j=np.argsort(-prob,kind='stable');end=np.flatnonzero(np.r_[np.diff(prob[j])!=0,True])
    weights=W[:,j];tp=np.cumsum(weights*t[j],1)[:,end];n=np.cumsum(weights,1)[:,end]
    aps.append((np.diff(tp,axis=1,prepend=0)*tp/np.maximum(n,1)).sum(1)/np.maximum(tp[:,-1],1))
   m=np.mean(aps,0)*100
   assert abs(m[0]-100*d['metrics']['mean_average_precision'])<1e-10
   M[a,seed]=m
   st=np.array(d['patch_stats']);h=(W@st.reshape(581,-1)).reshape(2001,3,5)
   F[a,seed]=(2*h[:,0]/np.maximum(1,h.sum(1)+h[:,0])).mean(1)*100
with open(Path(__file__).with_name('audit.csv'),'w') as f:
 out=csv.writer(f);out.writerow('arm mAP_pct gain_pp lower upper reg_min cls_min seg_min'.split())
 for a in ['B','A','T','BA','BT']:
  row=[a]
  for obj in (M,F):
   v=np.mean([obj[a,s] for s in (11,23,37)],0);diff=np.mean([obj[a,s]-obj['B',s] for s in (11,23,37)],0)
   stats=[v[0],diff[0],*np.percentile(diff[1:],[2.5,97.5])]
   if obj is M:row+=stats
   else: print(a,'F1',np.round(stats,4))
  row+=[np.mean(times[a,t]) for t in ('reg','cls','seg')];print(a,np.round(row[1:],4));out.writerow(row)
