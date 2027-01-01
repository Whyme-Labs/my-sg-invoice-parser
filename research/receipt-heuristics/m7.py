"""Actual-OCR learning and heuristic portfolio; pinned CORD data, offline research."""
from pathlib import Path
from io import BytesIO
import collections as C, json, sys, re, time, math, statistics, itertools
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import pickle
from scipy.stats import beta
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
import benchmark as b
import m6,m4
from receipt import candidates,features,lexical,baseline,geometry
from m5 import extended_candidates
from m3 import repairs

FILE='train-00001-of-00004-7dbbe248962764c5.parquet'
SHA='cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e'
SEED='receipt-m7-ocr-families-v1'
FIELDS=m6.F
VIEW=('block','sparse')
CUTS=(0.,.35,.5,.65,.75,.85,.95,.99)
def load_rows(file,split):
 out=[]
 for i,r in enumerate(pq.read_table(file,columns=['ground_truth']).to_pylist()):
  g=json.loads(r['ground_truth']);r=b.extract(g,split)
  # Exact and digit-masked geometry text; near-layout witness is a set of nonnumeric line skeletons.
  lines=[]
  for l in g['valid_line']:
   t=' '.join(x['text'].casefold() for x in l['words'])
   t=' '.join(re.findall(r'[a-z]+|D',re.sub(r'[0-9]+','D',t)))
   if t:lines.append(t)
  r.update(index=i,key=m6.H(split+':'+str(i)+':'+r['sig']),sketch=set(lines))
  out.append(r)
 return out
def near(x,y):
 a,z=x['sketch'],y['sketch']
 return len(a)>=8 and len(z)>=8 and len(a&z)/len(a|z)>=.80
def related(x,y):
 return x['sig']==y['sig'] or x['template']==y['template'] or near(x,y)
def freeze(old,new):
 # Quarantine every component connected to any exposed record, including transitively.
 pool=old+new; parent=list(range(len(pool)))
 def find(i):
  while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,x in enumerate(pool):
  for j in range(i):
   if related(x,pool[j]):parent[find(i)]=find(j)
 groups=C.defaultdict(list)
 for i,r in enumerate(pool):groups[find(i)].append((i,r))
 eligible=[];quarantine=0
 for group in groups.values():
  n=[r for i,r in group if i>=len(old)]
  if any(i<len(old) for i,_ in group):quarantine+=len(n)
  elif n:eligible.append(min(n,key=lambda r:m6.H(SEED+r['key'])))
 eligible.sort(key=lambda r:m6.H(SEED+'family'+r['key']))
 # One observation per component. Freeze before any OCR/fit.
 if len(eligible)<96:raise ValueError('insufficient unexposed families')
 k=min(72,len(eligible)-60)
 out={'train':eligible[:k],'dev':eligible[k:k+24],'test':eligible[k+24:k+60]}
 return out,dict(exposed=len(old),new=len(new),quarantined=quarantine,new_family_components=len(eligible),
  counts={s:len(rr) for s,rr in out.items()},indices={s:m6.digest([r['key'] for r in rr]) for s,rr in out.items()},
  labels={s:m6.digest([r['target'] for r in rr]) for s,rr in out.items()},near_jaccard=.8,sha=SHA,seed=SEED)
def read_tsv(im,psm,tess):
 w,failed,sec=m6.ocr(im,psm,'eng',tess)
 return w,failed,sec
def observe(im,tess,lang="eng"):
 im=m6.base_image(im);out={}
 for view,psm in zip(VIEW,(6,11)):
  w,failed,sec=m6.ocr(im,psm,lang,tess)
  out[view]=dict(words=w,size=im.size,failed=failed,seconds=sec)
 return out
def acquire(file,rows,tess):
 selected={r['index']:r for r in rows};out={};offset=0
 for batch in pq.ParquetFile(file).iter_batches(batch_size=4,columns=['image']):
  for k,x in enumerate(batch.to_pylist()):
   r=selected.get(offset+k)
   if r is None:continue
   with Image.open(BytesIO(x['image']['bytes'])) as im:v=observe(im,tess)
   out[r['key']]=dict(key=r['key'],target={f:r['target'][f] for f in FIELDS},views=v)
   if len(out)%8==0:print('observed',len(out),'/',len(rows),file=sys.stderr,flush=True)
  offset+=batch.num_rows
 assert len(out)==len(rows)
 return [out[r['key']] for r in rows]
def pool(record,semantic=False):
 # Two independent OCR views, each with observed token/currency joins; never manufacture a value.
 values=C.defaultdict(list)
 for name,v in record['views'].items():
  w=m6.normalized(v['words']);size=v['size'];cs=candidates(w,size)
  base=[(x,cs,0) for x in cs]+[(x,ctx,1) for x,ctx,_ in extended_candidates(w,size)]+[(x['candidate'],x['context'],2) for x in repairs(w,size)]
  for x,ctx,kind in base:
   x=m6.map_context(x,semantic);values[x['value']].append((name,x,ctx,kind))
 return values
NEG=re.compile(r'\b(?:subtotal|sub total|tax|pajak|ppn|discount|disc|change|kembali|cash|tunai|card|items|qty|points|balance|saving)\b')
def make_features(val,obs):
 # Aggregate value-level evidence, not per-token duplicate probabilities.
 fs=[features(x,cs,True) for _,x,cs,_ in obs]
 out={k:max(f.get(k,0.) for f in fs) for k in set().union(*(f.keys() for f in fs))}
 out.update(views=len({v for v,_,_,_ in obs}),occurrences=min(10,len(obs)),
  pure=sum(kind==0 for _,_,_,kind in obs)>0,join_only=all(kind!=0 for _,_,_,kind in obs),
  block=any(v=='block' for v,_,_,_ in obs),sparse=any(v=='sparse' for v,_,_,_ in obs),
  latest=max(x['row_frac'] for _,x,_,_ in obs),earliest=min(x['row_frac'] for _,x,_,_ in obs),
  right=max(x['x'] for _,x,_,_ in obs),positive=val>0,
  clean_total=any(lexical(x,'total_price') and not NEG.search(' '.join(x['ctx'])) for _,x,_,_ in obs),
  total_negative=any(NEG.search(' '.join(x['ctx'])) for _,x,_,_ in obs))
 for f in FIELDS:
  out['direct:'+f]=sum(bool(lexical(x,f)) for _,x,_,_ in obs)
  out['viewcue:'+f]=len({v for v,x,_,_ in obs if lexical(x,f)})
  out['priorcue:'+f]=max(lexical(dict(x,ctx=x['before']),f) for _,x,_,_ in obs)
  out['nextcue:'+f]=max(lexical(dict(x,ctx=x['after']),f) for _,x,_,_ in obs)
 return out
def matrices(rows,semantic=False):
 return [(r,[(v,make_features(v,obs),obs) for v,obs in sorted(pool(r,semantic).items())]) for r in rows]
def fit(rows,kind,field):
 x=[];y=[]
 for r,values in rows:
  for v,f,_ in values:x.append(f);y.append(int(v==r['target'][field]))
 vec=DictVectorizer(sparse=kind=='linear')
 # Bounded dense learner uses structural/cue primitives, not arbitrary token memorisation.
 if kind=='tree':x=[{k:v for k,v in f.items() if not k.startswith(('ctx:','before:','after:'))} for f in x]
 X=vec.fit_transform(x)
 assert 0<sum(y)<len(y)
 if kind=='linear':clf=LogisticRegression(C=.5,max_iter=500,class_weight='balanced',random_state=17).fit(X,y)
 else:clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,min_samples_leaf=10,l2_regularization=2.,class_weight='balanced',random_state=17,early_stopping=False).fit(X,y)
 return kind,vec,clf,len(y),sum(y)
def predict(rows,models):
 result=[]
 for r,values in rows:
  out={f:{} for f in FIELDS}
  if values:
   fs=[x[1] for x in values]
   for f,(kind,vec,clf,*_) in models.items():
    xx=fs if kind=='linear' else [{k:v for k,v in q.items() if not k.startswith(('ctx:','before:','after:'))} for q in fs]
    probs=clf.predict_proba(vec.transform(xx))[:,1]
    out[f]={v:float(p) for (v,_,_),p in zip(values,probs)}
  result.append(out)
 return result
def reference(rows,models):
 result=[]
 for r,values in rows:
  out={f:{} for f in FIELDS}
  for v,_,obs in values:
   fs=[features(x,cs,True) for _,x,cs,_ in obs]
   for f,(vec,clf,*_) in models.items():out[f][v]=float(max(clf.predict_proba(vec.transform(fs))[:,1]))
  result.append(out)
 return result
def hand(rows):
 out=[]
 for r,values in rows:
  cs=[x for _,_,obs in values for name,x,_,kind in obs if name=='block' and kind==0]
  # Include all observed values with zero baseline votes so reach is comparable.
  score={f:{v:0. for v,_,_ in values} for f in FIELDS}
  for f in FIELDS:
   v=baseline(cs,f)
   if v is not None:score[f][v]=1.
  out.append(score)
 return out
def blend(a,b,w):
 return [{f:{v:(1-w)*x[f][v]+w*y[f][v] for v in x[f]} for f in FIELDS} for x,y in zip(a,b)]
def stats(rows,scores,f,cut):
 c=C.Counter()
 for (r,values),s in zip(rows,scores):
  g=r['target'][f];d=s[f];c['present']+=g is not None;c['reach']+=g is not None and g in d
  v=max(d,key=lambda v:(d[v],-v),default=None)
  p=v if v is not None and d[v]>=cut else None
  c['accepted']+=p is not None;c['correct']+=p is not None and p==g
  c['wrong_present']+=p is not None and g is not None and p!=g
  c['unlabeled_output']+=p is not None and g is None
  c['missing_present']+=p is None and g is not None
 n=c['accepted'];e=n-c['correct']
 return dict(c,f1=2*c['correct']/max(1,n+c['present']),error_upper95=float(beta.ppf(.95,e+1,n-e)) if e<n else 1.)
def evaluate(rows,scores,cuts):
 fields={f:stats(rows,scores,f,cuts[f]) for f in FIELDS};rec=C.Counter()
 for (r,_),values in zip(rows,scores):
  accepted={}
  for f in FIELDS:
   d=values[f];v=max(d,key=lambda v:(d[v],-v),default=None)
   accepted[f]=v if v is not None and d[v]>=cuts[f] else None
  g=r['target'];known=[f for f in FIELDS if g[f] is not None]
  rec['records']+=1;rec['known_records']+=bool(known)
  rec['all_known_exact']+=bool(known) and all(accepted[f]==g[f] for f in known)
  rec['exact_vector']+=accepted==g
  rec['wrong_known_record']+=any(accepted[f] is not None and accepted[f]!=g[f] for f in known)
  rec['unlabeled_output_record']+=any(accepted[f] is not None and g[f] is None for f in FIELDS)
  rec['review_all']+=all(v is None for v in accepted.values())
 return dict(fields=fields,records=dict(rec),macro_f1=float(np.mean([r['f1'] for r in fields.values()])),
  correct=sum(r.get('correct',0) for r in fields.values()),reach=sum(r.get('reach',0) for r in fields.values()),
  call_seconds_mean=statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r,_ in rows),
  failed_calls=sum(v['failed'] for r,_ in rows for v in r['views'].values()))
def calibrate(rows,pred):
 return {f:max(CUTS,key=lambda c:(stats(rows,pred,f,c)['f1'],c)) for f in FIELDS}
def external(folder,private,tess,mode):
 rows,audit=m6.read_labels(folder);by=C.defaultdict(list)
 for r in rows:
  if r['family'] and r['target']['total_price'] is not None:by[r['family']].append(r)
 old=sorted(by,key=lambda f:m6.H(m6.SEED+'family'+f))[:48]
 remain=sorted(set(by)-set(old),key=lambda f:m6.H(SEED+'transfer'+f))[:24]
 chosen=[min(by[f],key=lambda r:m6.H(SEED+r['id'])) for f in remain]
 assert len(chosen)==24 and not set(remain)&set(old)
 seal=dict(source_pin=m6.PIN,source_sha=m6.SHA,excluded_groups=len(old),n=len(chosen),
   selection=m6.digest([r['id'] for r in chosen]),labels=m6.digest([r['target'] for r in chosen]))
 p=private/'transfer-seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 cache=private/'transfer.json'
 if cache.exists():return json.loads(cache.read_text()),seal
 if mode=='replay':raise FileNotFoundError(cache)
 z,entries=m6.image_map(folder);out=[]
 with z:
  for r in chosen:
   with Image.open(BytesIO(z.read(entries[r['id']]))) as im:v=observe(im,tess,'ara+eng')
   out.append(dict(key=m6.H(r['id']),target=r['target'],views=v))
   if len(out)%8==0:print('transfer',len(out),'/',len(chosen),file=sys.stderr,flush=True)
 cache.write_text(m6.canon(out)+'\n')
 return out,seal

def run(root,new,private,tess,mode,transfer_folder=None):
 if mode not in ('collect','replay'):raise ValueError(mode)
 for name,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/name)==sha
 old=[]
 for split,sha in b.SHA.items():
  p=next(root.glob(split+'*.parquet'));assert m6.sha_file(p)==sha;old+=load_rows(p,split)
 p=new/FILE;assert m6.sha_file(p)==SHA
 parts,seal=freeze(old,load_rows(p,'new'))
 private.mkdir(exist_ok=True,parents=True)
 frozen=private/'seal.json'
 if frozen.exists():assert json.loads(frozen.read_text())==seal
 else:frozen.write_text(m6.canon(seal)+'\n')
 old_reference=b.data(root)[0]['train'];ref={f:b.fit(old_reference,True,f) for f in FIELDS}
 def cache(split):
  c=private/(split+'.json')
  if c.exists():return json.loads(c.read_text())
  if mode=='replay':raise FileNotFoundError(c)
  rows=acquire(p,parts[split],tess);c.write_text(m6.canon(rows)+'\n');return rows
 tr,dev=map(matrices,[cache('train'),cache('dev')])
 models={kind:{f:fit(tr,kind,f) for f in FIELDS} for kind in ('linear','tree')}
 def portfolio(rows):
  r=reference(rows,ref);l=predict(rows,models['linear']);t=predict(rows,models['tree'])
  return dict(hand=hand(rows),reference=r,linear=l,tree=t,mix25=blend(l,t,.25),mix50=blend(l,t,.5),mix75=blend(l,t,.75))
 dp=portfolio(dev);cuts={k:calibrate(dev,p) for k,p in dp.items()};cuts['hand']={f:.5 for f in FIELDS}
 dm={k:evaluate(dev,p,cuts[k]) for k,p in dp.items()}
 best=max((k for k in dp if k not in ('hand','reference')),key=lambda k:(dm[k]['macro_f1'],k))
 selection=dict(cuts=cuts,selected=best)
 fz=private/'frozen-policy.json'
 if fz.exists():assert json.loads(fz.read_text())==selection
 else:fz.write_text(m6.canon(selection)+'\n')
 test=matrices(cache('test'));tp=portfolio(test)
 result=dict(seal=seal,selection=selection,model_pickle_bytes={k:len(pickle.dumps(mm,protocol=5)) for k,mm in models.items()},train_pairs={k:{f:list(m[-2:]) for f,m in mm.items()} for k,mm in models.items()},
  dev=dm,test={k:evaluate(test,p,cuts[k]) for k,p in tp.items()},
  fixed65={k:evaluate(test,p,{f:.65 for f in FIELDS}) for k,p in tp.items()},
  strict95={k:evaluate(test,p,{f:.95 for f in FIELDS}) for k,p in tp.items()})
 if transfer_folder is not None:
  rows,transfer_seal=external(transfer_folder,private,tess,mode)
  tt=matrices(rows,semantic=True);pred=portfolio(tt)
  result['transfer']=dict(seal=transfer_seal,selected=best,variants={k:evaluate(tt,p,cuts[k]) for k,p in pred.items()},
   fixed65={k:evaluate(tt,p,{f:.65 for f in FIELDS}) for k,p in pred.items()})
 return result
if __name__=='__main__':
 print(json.dumps(run(*map(Path,sys.argv[1:5]),sys.argv[5],Path(sys.argv[6]) if len(sys.argv)>6 else None),sort_keys=True,indent=2))
