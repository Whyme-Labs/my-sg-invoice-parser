"""M16 local-only learned total ranker; train/calibrate on CORD M7 only."""
import collections as C, json,sys,re,zipfile,statistics,math,random
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import beta
import m15,m14,m7,m6,m8,receiptbench_intake as src
from receipt import geometry,candidates,baseline
SEED='receiptbench-m16-2027-01-02'
FIELD='total_price'
TOTAL=m15.TOTAL
ANTI=m15.ANTI
CUE_KIND=re.compile(r'(?i)\b(?:grand total|amount due|total due|total paid|total amount|balance due|fare total|amount payable|net total|nett total|jumlah|total bayar|total pembayaran|total belanja)\b')
NUMBER=re.compile(r'(?i)\b(?:invoice|receipt|order|phone|tel|date|time|qty|quantity|table|reference|account)\b')
def reconstruct(root,old,new,rq,kor,prev,cache):
 prior,oldseal=m15.seal(root,old,new,rq,kor,prev)
 fam,rr,cr=src.source_overlap(rq,old,new,None);rows=[]
 with zipfile.ZipFile(root/'ReceiptBench_json_v1.zip') as z:
  es,dups=src.members(z,{'.json'});assert not dups
  for k,i in sorted(es.items()):
   d=json.loads(z.read(i));s=src.sellers(d);ro=src.roster(d['detail']);bad=bool(src.CONTACT.search(str(d)) or any(m6.H(x) in fam for x in s) or ro in rr or ro in cr)
   det=[(m8.name(x.get('content')),src.exact_money(x.get('amount'))) for x in d['detail'] if isinstance(x,dict)]
   rows.append([k,s,ro,bad,src.exact_money(d['orig_total']),src.ordered_date(d['orig_invoice_time']),d['type'],[d['orig_total'],d['orig_invoice_time']],[(a,v) for a,v in det if a and v is not None]])
 fp=json.loads((prev/'rb-fp.json').read_text());assert [r[0] for r in rows]==[x[0] for x in fp]
 others={k:json.loads((prev/f).read_text()) for k,f in [('cord','cord-fp.json'),('receiptqa','rq-fp.json'),('korie','korie-fp.json')]}
 eligible,audit=m15.families(rows,fp,others);assert audit==oldseal['audit']
 oldkeys={r[0] for r in prior};assert len(oldkeys)==36
 pool=[rows[i] for i in eligible if rows[i][0] not in oldkeys];assert len(pool)==1704
 by=C.defaultdict(list)
 for r in pool:by[r[6]].append(r)
 for t in by:by[t].sort(key=lambda r:m6.H(SEED+'held'+r[0]))
 chosen=[]
 for j in range(48):
  t=sorted(by)[j%len(by)]
  if by[t]:chosen.append(by[t].pop(0))
 while len(chosen)<48:
  s=min((r for rr in by.values() for r in rr),key=lambda r:m6.H(SEED+'fill'+r[0]))
  chosen.append(s);by[s[6]].remove(s)
 assert not oldkeys.intersection(r[0] for r in chosen)
 seal=dict(seed=SEED,prior_seal=oldseal['selection'],excluded_prior=len(oldkeys),eligible_before=len(pool),remaining_after=len(pool)-len(chosen),selected=len(chosen),types=dict(C.Counter(r[6] for r in chosen)),selection=m6.digest([r[0] for r in chosen]))
 p=cache/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 return chosen,seal
def field_pool(views):
 # Every emitted value is a strict observed token, no arithmetic fabrication.
 pool=C.defaultdict(list)
 for k,v in views.items():
  rows=geometry(v['words']);w,h=v['size']
  for i,row in enumerate(rows):
   ctx=' '.join(t[0] for t in row);prev=' '.join(t[0] for t in rows[i-1]) if i else '';nxt=' '.join(t[0] for t in rows[i+1]) if i+1<len(rows) else ''
   for j,t in enumerate(row):
    v0=src.exact_money(t[0].strip('$€£'))
    if v0 is None:continue
    pool[v0].append(dict(view=k,y=(t[2]+t[4])/2/max(1,h),x=(t[1]+t[3])/2/max(1,w),right=float(j==len(row)-1),frac=i/max(1,len(rows)-1),total=float(bool(TOTAL.search(ctx))),strong=float(bool(CUE_KIND.search(ctx))),negative=float(bool(ANTI.search(ctx))),number=float(bool(NUMBER.search(ctx))),prev=float(bool(TOTAL.search(prev))),next=float(bool(TOTAL.search(nxt))),currency=float(bool(re.search(r'[$€£]|\b(?:rp|rm|idr|myr|usd|sgd)\b',ctx,re.I))),decimal=float('.' in t[0]),nrow=min(8,sum(src.exact_money(x[0].strip('$€£')) is not None for x in row))/8))
 features={}
 for val,obs in pool.items():
  f={k+':max':max(o[k] for o in obs) for k in obs[0] if k!='view'}
  for k in ('total','strong','negative','number','prev','next'):
   f[k+':clean']=max(o[k]*(1-o['negative'])*(1-o['number']) for o in obs)
  f.update(views=len({o['view'] for o in obs}),occurrences=min(8,len(obs)),rank=sum(n<val for n in pool)/max(1,len(pool)),positive=float(val>0),log=math.log1p(abs(val))/20,
   spread_y=max(o['y'] for o in obs)-min(o['y'] for o in obs),cross_same_row=float(any(a['view']!=b['view'] and abs(a['y']-b['y'])<=.03 for a in obs for b in obs)))
  features[val]=f
 return features
def matrix(rows):return [(r,field_pool(r['views'])) for r in rows]
def train(rows,kind):
 vec=DictVectorizer(sparse=False);xs=[];ys=[];weights=[]
 for r,p in rows:
  gold=r['target'][FIELD]
  if gold is None:continue
  for v,f in p.items():xs.append(f);ys.append(int(v==gold));weights.append(1/max(1,len(p)))
 X=vec.fit_transform(xs);y=np.asarray(ys)
 if kind=='pair':
  pairs=[];labels=[]
  for r,p in rows:
   g=r['target'][FIELD]
   if g not in p:continue
   keys=sorted(p);a=vec.transform([p[g]])[0]
   for k in keys:
    if k==g:continue
    b=vec.transform([p[k]])[0];pairs.extend([a-b,b-a]);labels.extend([1,0])
  mdl=LogisticRegression(C=.5,max_iter=300,random_state=17).fit(pairs,labels)
 elif kind=='linear':
  mdl=LogisticRegression(C=.5,max_iter=300,class_weight='balanced',random_state=17).fit(X,y,sample_weight=weights)
 else:mdl=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=8,min_samples_leaf=8,early_stopping=False,l2_regularization=2.,class_weight='balanced',random_state=17).fit(X,y,sample_weight=weights)
 return kind,vec,mdl,dict(candidates=len(y),positive=int(y.sum()),feature_count=X.shape[1])
def predict(rows,model):
 kind,vec,mdl,_=model;out=[]
 for r,p in rows:
  if not p:out.append({});continue
  keys=sorted(p);x=vec.transform([p[k] for k in keys])
  if kind=='pair':
   # Pairwise rank probability is only relative; singleton no evidence gate.
   z=x@mdl.coef_[0];sc=1/(1+np.exp(-np.clip(z-np.median(z),-40,40)))
  else:sc=mdl.predict_proba(x)[:,1]
  out.append(dict(zip(keys,map(float,sc))))
 return out
def score(rows,pred,cut=0.,margin=0.):
 c=C.Counter()
 for (r,p),d in zip(rows,pred):
  g=r['target'][FIELD];c['n']+=g is not None;c['reach']+=g in d if g is not None else 0
  k=sorted(d,key=lambda v:(-d[v],v));v=k[0] if k and d[k[0]]>=cut and (len(k)<2 or d[k[0]]-d[k[1]]>=margin) else None
  c['accepted']+=v is not None;c['correct']+=v is not None and v==g;c['wrong']+=v is not None and v!=g
 return dict(c,f1=2*c['correct']/max(1,c['n']+c['accepted']),upper95=float(beta.ppf(.95,c['wrong']+1,c['accepted']-c['wrong'])) if c['accepted']>c['wrong'] else 1.)
def run(root,old,new,rq,kor,prev,cache,tess,m7cache):
 # Prior M7 actual CORD TRAIN/DEV, explicitly no held training or calibration.
 tr=matrix(json.loads((m7cache/'train.json').read_text()));dev=matrix(json.loads((m7cache/'dev.json').read_text()))
 assert len(tr)==72 and len(dev)==24 and not {r['key'] for r,p in tr}&{r['key'] for r,p in dev}
 models={k:train(tr,k) for k in ('linear','tree','pair')}
 policies={};devresults={}
 for k,m in models.items():
  pp=predict(dev,m)
  grid=[(cut,margin,score(dev,pp,cut,margin)) for cut in (0.,.5,.65,.8,.9,.95) for margin in (0.,.04,.08)]
  sel=max(grid,key=lambda x:(x[2]['f1'],x[0],x[1]))
  policies[k]=sel[:2];devresults[k]={'selected':sel[2],'full':score(dev,pp)}
 best=max(models,key=lambda k:(devresults[k]['selected']['f1'],k))
 frozen=dict(selected=best,policies=policies,dev=devresults,train={k:m[-1] for k,m in models.items()},train_cache_sha=m6.sha_file(m7cache/'train.json'),dev_cache_sha=m6.sha_file(m7cache/'dev.json'))
 s=cache/'policy.json'
 if s.exists():assert json.loads(s.read_text())==json.loads(m6.canon(frozen))
 else:s.write_text(m6.canon(frozen)+'\n')
 rows,seal=reconstruct(root,old,new,rq,kor,prev,cache)
 print('sealed',len(rows),file=sys.stderr,flush=True)
 obs=m15.observe(root,rows,cache,tess);kept=[(r,o) for r,o in zip(rows,obs) if not o['quarantine']]
 test=matrix([dict(target={FIELD:r[4]},views=o['views']) for r,o in kept]);m15result=m15.metrics(rows,obs)
 pp={k:predict(test,m) for k,m in models.items()}
 full={k:score(test,values) for k,values in pp.items()}
 # Paired fixed M15 vs learned point rank, same strict candidate set.
 base=[m15.total_scan(r['views']) for r,p in test]
 def top(d):return sorted(d,key=lambda v:(-d[v],v))[0] if d else None
 # M15 tie uses str value, not numeric order.
 bb=[m15.rank(d) for d in base];ll=[top(d) for d in pp['linear']]
 gold=[r['target'][FIELD] for r,p in test]
 rng=random.Random(16);deltas=[]
 def f1(pred,ids):return 2*sum(pred[i] is not None and pred[i]==gold[i] for i in ids)/max(1,len(ids)+sum(pred[i] is not None for i in ids))
 for _ in range(2000):
  ids=[rng.randrange(len(gold)) for _ in gold];deltas.append(f1(ll,ids)-f1(bb,ids))
 deltas.sort()
 paired=dict(rescues=sum(a!=g and b==g for a,b,g in zip(bb,ll,gold)),regressions=sum(a==g and b!=g for a,b,g in zip(bb,ll,gold)),delta_95=[deltas[50],deltas[1949]] if deltas else [])
 # Prior M7 linears use additional observed token joins and context features.
 # Only diagnostic: do not select based on held results.
 tr7=m7.matrices(json.loads((m7cache/'train.json').read_text()))
 dv7=m7.matrices(json.loads((m7cache/'dev.json').read_text()))
 m7model={FIELD:m7.fit(tr7,'linear',FIELD)}
 dp=m7.predict(dv7,m7model)
 cut=m7.calibrate(dv7,dp)[FIELD]
 hold7=m7.matrices([r for r,p in test])
 hp=m7.predict(hold7,m7model)
 prior7=dict(cut=cut,full=m7.stats(hold7,hp,FIELD,0.),selected=m7.stats(hold7,hp,FIELD,cut))

 selected={k:score(test,predict(test,m),*policies[k]) for k,m in models.items()}
 # Carry forward actual M15 header baseline; change total only.
 result=dict(seal=seal,train_policy=frozen,scored=len(kept),quarantine=len(rows)-len(kept),m15=m15result,learned_full=full,learned_selected=selected,paired_diagnostic=paired,prior_m7_linear_diagnostic=prior7,
  limitations='Actual OCR CORD train/dev only, no target-source training, fixed prior family quarantine. Original labels not independently verified printed; calibration gates insufficient for release. Pair score relative, not probability of correctness.')
 return result
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
