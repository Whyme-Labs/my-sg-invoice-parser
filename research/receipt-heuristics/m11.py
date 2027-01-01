"""M11: field hypothesis fusion with printed evidence and bounded tuple consistency."""
import collections as C,sys,json,math,time,statistics,zipfile,itertools
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from PIL import Image
import m8,m9,m10,m7,m6,benchmark as b
from receipt import geometry,norm
SEED='receipt-m11-field-fusion-v1'
FIELDS=m8.FIELDS
def freeze(oldfolder,newfolder):
 old=[]
 for s,sha in b.SHA.items():
  p=next(oldfolder.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;old+=m7.load_rows(p,s)
 p=newfolder/m7.FILE;assert m6.sha_file(p)==m7.SHA;old+=m7.load_rows(p,'m7')
 new=[]
 for f,sha in m8.FILES.items():
  p=newfolder/f;assert m6.sha_file(p)==sha;new+=m8.load_file(p,f)
 pool=old+new;par=list(range(len(pool)))
 def find(i):
  while i!=par[i]:par[i]=par[par[i]];i=par[i]
  return i
 for i,r in enumerate(pool):
  for j in range(i):
   if m7.related(r,pool[j]):par[find(i)]=find(j)
 by=C.defaultdict(list)
 for i,r in enumerate(pool):by[find(i)].append((i,r))
 el=[]
 for g in by.values():
  fresh=[r for i,r in g if i>=len(old)]
  if fresh and not any(i<len(old) for i,r in g):el.append(min(fresh,key=lambda r:m6.H(m8.SEED+r['key'])))
 el.sort(key=lambda r:m6.H(m8.SEED+'family'+r['key']));assert len(el)==340
 m8sel={s:m6.digest([r['key'] for r in el[a:z]]) for s,a,z in [('train',0,80),('dev',80,104),('test',104,144)]}
 rem=sorted(el[144:],key=lambda r:m6.H(m9.SEED+r['key']))
 m9sel={s:m6.digest([r['key'] for r in rem[a:z]]) for s,a,z in [('dev',0,24),('test',24,64)]}
 rem=sorted(rem[64:],key=lambda r:m6.H(m10.SEED+r['key']));assert len(rem)==132
 m10sel={s:m6.digest([r['key'] for r in rem[a:z]]) for s,a,z in [('dev',0,24),('aborted',24,60),('test',60,96)]}
 held=sorted(rem[96:],key=lambda r:m6.H(SEED+r['key']));assert len(held)==36
 return held,dict(seed=SEED,m8=m8sel,m9=m9sel,m10=m10sel,remaining_before=36,remaining_after=0,source_sha=m8.FILES,test=m6.digest([r['key'] for r in held]),labels=m6.digest([r['items'] for r in held]))
def source_views(r):
 # Do not count projection and its derived fusion as independent votes, same deskew source.
 return [v for v in ('block','sparse','contrast','projection','reread') if v in r['views']]
def view_group(v):return 'contrast_family' if v in ('contrast','projection','reread') else v
def row_candidates(r,model):
 rows=[]
 for v in source_views(r):
  obs,sc=m8.probs(r,v,{'linear':model});scores=sc.get('linear',[]);off=0;w,h=r['views'][v]['size']
  for i,row in enumerate(obs):
   if not row:continue
   tt=[t for t,_,_ in row];s=scores[off:off+len(tt)];off+=len(tt)
   text=' '.join(t[0] for t in tt);summary=bool(m8.SUMMARY.search(text))
   y0=min(t[2] for t in tt)/h;y1=max(t[4] for t in tt)/h;cy=(y0+y1)/2
   rh=max(.002,y1-y0);nums=[j for j,t in enumerate(tt) if any(m8.val(t[0],f) is not None for f in FIELDS[1:])]
   cand=[]
   for j,t in enumerate(tt):
    x0,x1=t[1]/w,t[3]/w
    for f in FIELDS[1:]:
     val=m8.val(t[0],f)
     if val is None:continue
     prob=s[j].get(f,0.);cand.append(dict(field=f,value=val,p=prob,view=v,x0=x0,x1=x1,y0=t[2]/h,y1=t[4]/h,
      order=j/max(1,len(tt)-1),num_order=nums.index(j)/max(1,len(nums)-1) if j in nums else 0.,length=1,summary=summary))
   # Enumerate contiguous printed name spans, including alphanumeric brand terms; never join across views or noncontiguous tokens.
   for j in range(len(tt)):
    if m8.name(tt[j][0]) is None or s[j].get('name',0)<.10:continue
    for end in range(j+1,min(len(tt),j+6)+1):
     parts=tt[j:end];pp=[s[k].get('name',0.) for k in range(j,end)]
     if any(m8.name(t[0]) is None or p<.10 for t,p in zip(parts,pp)):break
     # Reverse OCR x-order only for predominantly Arabic, same as prior M8.
     words=[t[0] for t in parts]
     if sum(len(m8.AR.findall(x)) for x in words)>sum(len(m8.re.findall('[a-z]',x)) for x in words):words=words[::-1]
     value=m8.name(' '.join(words))
     if value:
      cand.append(dict(field='name',value=value,p=float(np.mean(pp)),view=v,x0=min(t[1] for t in parts)/w,x1=max(t[3] for t in parts)/w,
       y0=min(t[2] for t in parts)/h,y1=max(t[4] for t in parts)/h,order=j/max(1,len(tt)-1),num_order=0.,length=len(parts),summary=summary))
   if cand:rows.append(dict(view=v,y=cy,h=rh,c=cand,summary=summary))
 return rows
def cluster(rows):
 # Geometry-based rows: group only different OCR views with close normalized center.
 # Each view contributes at most one row; no arbitrary merge between neighboring physical rows.
 out=[]
 for r in sorted(rows,key=lambda x:(x['y'],x['view'])):
  choices=[]
  for i,g in enumerate(out):
   if r['view'] in {x['view'] for x in g}:continue
   center=float(np.median([x['y'] for x in g]));hh=float(np.median([x['h'] for x in g]))
   d=abs(center-r['y'])
   if d<=max(.003,min(.018,.52*max(hh,r['h']))):choices.append((d,i))
  if choices:out[min(choices)[1]].append(r)
  else:out.append([r])
 return sorted(out,key=lambda g:np.median([x['y'] for x in g]))
def same_pos(a,c):
 # Candidate observations of the same printed token can overlap even if OCR boxes vary.
 # Distinct x occurrences of equal printed numeric values stay separate.
 x=max(0,min(a['x1'],c['x1'])-max(a['x0'],c['x0']))
 return x/max(.001,min(a['x1']-a['x0'],c['x1']-c['x0']))>.25 or abs((a['x0']+a['x1']-c['x0']-c['x1'])/2)<.018
def consolidate(g):
 by=C.defaultdict(list)
 for r in g:
  for c in r['c']:
   key=(c['field'],c['value']);arr=by[key]
   match=next((i for i,oo in enumerate(arr) if same_pos(c,oo[0])),None)
   if match is None:arr.append([c])
   else:arr[match].append(c)
 out={f:[] for f in FIELDS}
 for (f,v),groups in by.items():
  for obs in groups:
   best=max(obs,key=lambda o:(o['p'],-o['x0'],o['view']))
   ps=[o['p'] for o in obs];vs={view_group(o['view']) for o in obs}
   feat=[max(ps),float(np.mean(ps)),min(ps),len(vs)/3,min(1,len(obs)/5),best['x0'],best['x1'],best['x1']-best['x0'],
      best['order'],best['num_order'],min(1,best['length']/6),float(np.mean([o['summary'] for o in obs])),
      float(np.median([r['y'] for r in g])),len({view_group(r['view']) for r in g})/3,float(f=='name' and any(c.isalpha() for c in str(v))),
      float(f!='name' and v>=100),float(f=='qty' and v<=1000),float('block' in vs),float('sparse' in vs),float('contrast_family' in vs)]
   # Compact structural candidates, feature vector does not contain text/merchant identity.
   score=max(ps)+.12*(len(vs)-1)-.10*float(best['summary'])
   out[f].append(dict(field=f,value=v,obs=obs,feat=feat,score=score,loc=(best['x0'],best['x1']),best=best))
 for f in FIELDS:
  # Keep observed alternatives, including actual role scores below the argmax, top bounded.
  out[f]=sorted(out[f],key=lambda c:(-c['score'],str(c['value']),c['loc']))[:(12 if f=='name' else 8)]
 return out
def matrices(r,model):
 return [dict(fields=consolidate(g),y=float(np.median([x['y'] for x in g])),summary=all(x['summary'] for x in g)) for g in cluster(row_candidates(r,model))]
def match_gold(rows,gold):
 # Weak labels only in training. One-to-one row-to-item based on name match or >=2 observed matching numerical fields.
 if not rows or not gold:return []
 a=np.zeros((len(rows),len(gold)),dtype=float)
 for i,r in enumerate(rows):
  for j,g in enumerate(gold):
   matches={f:(g[f] is not None and any(c['value']==g[f] for c in r['fields'][f])) for f in FIELDS}
   n=sum(matches[f] for f in FIELDS[1:])
   if not(matches['name'] or n>=2):continue
   a[i,j]=3*matches['name']+n+.01*(1-abs(i/max(1,len(rows)-1)-j/max(1,len(gold)-1)))
 ii,jj=linear_sum_assignment(-a)
 return [(i,j) for i,j in zip(ii,jj) if a[i,j]>=2]
def fit(rows,matrices):
 data={f:[] for f in FIELDS};audit=C.Counter()
 for r,rr in zip(rows,matrices):
  matches=match_gold(rr,r['gold']);audit['matched_rows']+=len(matches);audit['gold_items']+=len(r['gold']);audit['candidate_rows']+=len(rr)
  for i,j in matches:
   g=r['gold'][j]
   for f in FIELDS:
    if g[f] is None:continue
    for c in rr[i]['fields'][f]:data[f].append((c['feat'],int(c['value']==g[f])))
 models={}
 for f,rr in data.items():
  y=[z[1] for z in rr];audit[f+':n']=len(y);audit[f+':pos']=sum(y)
  if sum(y)>=3 and len(y)-sum(y)>=3:
   X=np.asarray([z[0] for z in rr]);model=LogisticRegression(C=.5,class_weight='balanced',max_iter=300,random_state=17).fit(X,y);models[f]=model
 return models,dict(audit)
def score_candidates(rows,models,mode):
 for r in rows:
  for f,z in r['fields'].items():
   if mode=='learned' and f in models and z:
    pp=models[f].predict_proba(np.asarray([c['feat'] for c in z]))[:,1]
    for c,p in zip(z,pp):c['rank']=float(p)
   else:
    for c in z:c['rank']=min(.99,c['score'])
 return rows
def conflicts(a,b):
 if a is None or b is None:return False
 # Reject role reuse even across slightly shifted views, not just numeric value equality.
 for x in a['obs']:
  for y in b['obs']:
   if same_pos(x,y):return True
 return False
def arithmetic(q,u,p):
 if q is None or u is None or p is None:return 0
 q,u,p=q['value'],u['value'],p['value']
 return 1 if abs(q*u-100*p)<=100 else -1
def choose_tuple(row,models,mode,cut,bonus):
 if row['summary']:return None
 fc=row['fields'];opts={}
 for f in FIELDS:
  opts[f]=[c for c in sorted(fc[f],key=lambda v:(-v['rank'],-v['score'],str(v['value'])))[:4] if c['rank']>=cut]
 if not opts['name']:return None
 best=None
 for nm in opts['name']:
  for q,u,p in itertools.product([None]+opts['qty'],[None]+opts['unit'],[None]+opts['price']):
   cand=[nm,q,u,p];chosen=[x for x in cand if x is not None]
   if len(chosen)<2 or any(conflicts(a,b) for a,b in itertools.combinations(chosen,2)):continue
   # Soft arithmetic tie-break only when all three numbers are independently observed.
   ar=arithmetic(q,u,p);score=sum(x['rank']-cut for x in chosen)+bonus*ar
   # No reward solely for completing a tuple; no invented values. Positive margins drive inclusion.
   key=(score,sum(x['rank'] for x in chosen),len(chosen))
   if best is None or key>best[0]:
    vals={f:(c['value'] if c else None) for f,c in zip(FIELDS,cand)}
    conf={f:c['rank'] for f,c in zip(FIELDS,cand) if c is not None}
    evidence={f:[dict(view=x['view'],box=[x['x0'],x['y0'],x['x1'],x['y1']]) for x in c['obs']] for f,c in zip(FIELDS,cand) if c is not None}
    best=(key,dict(value=vals,confidence=conf,evidence=evidence,arithmetic=ar))
 return best[1] if best else None
def pred(mats,models,mode,cut,bonus):
 out=[]
 for rows in mats:
  score_candidates(rows,models,mode);rr=[]
  for r in rows:
   z=choose_tuple(r,models,mode,cut,bonus)
   if z:rr.append(z)
  out.append(rr)
 return out
def baseline(r,role,cuts):
 p={}
 for v in ('block','sparse','contrast','projection'):
  if v not in r['views']:continue
  obs,pr=m8.probs(r,v,{'linear':role});p[v]=m8.reconstruct(obs,pr.get('linear',[]),'linear',cuts,True)
 p['m8']=p['sparse']
 p['m9']=p.get('contrast',[]) if m9.confidence(p.get('contrast',[]))>m9.confidence(p['m8']) else p['m8']
 p['m10']=p.get('projection',[]) if m9.confidence(p.get('projection',[]))>m9.confidence(p['m9']) else p['m9']
 return p
def paired(rows,a,z,fields=FIELDS,limit=None):
 out={}
 for f in fields:
  rescue=regress=0
  for r,p,q in zip(rows,a,z):
   gold=C.Counter(x[f] for x in (r['gold'][:limit] if limit else r['gold']) if x[f] is not None)
   p=gold&C.Counter(x['value'][f] for x in (p[:limit] if limit else p) if x['value'][f] is not None)
   q=gold&C.Counter(x['value'][f] for x in (q[:limit] if limit else q) if x['value'][f] is not None)
   rescue+=sum((q-p).values());regress+=sum((p-q).values())
  out[f]=dict(rescues=rescue,regressions=regress)
 return out
def bootstrap(rows,base,new,fields,limit=None):
 def counts(row,p):
  gold=row['gold'][:limit] if limit else row['gold'];p=p[:limit] if limit else p
  out=[]
  for f in fields:
   g=C.Counter(x[f] for x in gold if x[f] is not None);z=C.Counter(x['value'][f] for x in p if x['value'][f] is not None)
   out.append([sum(g.values()),sum(z.values()),sum((g&z).values())])
  g=C.Counter(tuple(x[f] for f in fields) for x in gold);z=C.Counter(tuple(x['value'][f] for f in fields) for x in p)
  out.append([sum(g.values()),sum(z.values()),sum((g&z).values())]);return out
 a=np.array([counts(r,p) for r,p in zip(rows,base)]);z=np.array([counts(r,p) for r,p in zip(rows,new)])
 ix=np.random.default_rng(11).integers(0,len(rows),(1000,len(rows)))
 def f1(v):
  s=v[ix].sum(axis=1);return 2*s[:,:,2]/np.maximum(1,s[:,:,0]+s[:,:,1])
 d=f1(z)-f1(a)
 return dict(macro_delta95=[float(t) for t in np.quantile(np.mean(d[:,:-1],axis=1),[.025,.975])],tuple_delta95=[float(t) for t in np.quantile(d[:,-1],[.025,.975])],groups=len(rows))
def pool_reach(rows,mats,fields,limit=None):
 out={f:C.Counter() for f in fields};full=C.Counter()
 for r,mat in zip(rows,mats):
  gold=r['gold'][:limit] if limit else r['gold']
  for g in gold:
   wanted=[f for f in fields if g[f] is not None]
   if not wanted:continue
   for f in wanted:
    out[f]['gold']+=1;out[f]['reachable']+=any(c['value']==g[f] for row in mat for c in row['fields'][f])
   full['items']+=1;full['same_row_all_fields']+=any(all(any(c['value']==g[f] for c in row['fields'][f]) for f in wanted) for row in mat)
 return dict(fields={f:dict(x) for f,x in out.items()},same_row=dict(full))
def receiptqa(folder,private,tess,n=16):
 # Exclude every M6/M7/M8 normalized merchant-label group. Strict local research evaluation.
 rows,audit=m6.read_labels(folder);by=C.defaultdict(list)
 for r in rows:
  if r['family'] and r['target']['total_price'] is not None:by[r['family']].append(r)
 old6=sorted(by,key=lambda f:m6.H(m6.SEED+'family'+f))[:48]
 old7=sorted(set(by)-set(old6),key=lambda f:m6.H(m7.SEED+'transfer'+f))[:24]
 old8=sorted(set(by)-set(old6)-set(old7),key=lambda f:m6.H(m8.SEED+'transfer'+f))[:18]
 rem=set(by)-set(old6)-set(old7)-set(old8);assert len(rem)==58
 groups=sorted(rem,key=lambda f:m6.H(SEED+'transfer'+f))[:n]
 chosen=[min(by[f],key=lambda r:m6.H(SEED+r['id'])) for f in groups]
 targets={};count=C.Counter()
 with zipfile.ZipFile(folder/'test_label.zip') as z:
  for mem in z.infolist():
   k=Path(mem.filename).stem
   if not mem.filename.endswith('.json') or k not in {r['id'] for r in chosen}:continue
   h=C.defaultdict(list)
   for x in json.loads(z.read(mem)):
    if x['source']=='Human':h[norm(x['question'])].append(x['answer'])
   items=[]
   for i in range(1,5):
    t={f:None for f in FIELDS}
    for f,q in [('name',f'what is the name of item {i}?'),('qty',f'what is the quantity of item {i} ?'),('price',f'what is the total price of item {i} ?')]:
     v=h[q]
     if len(v)!=1:continue
     if norm(str(v[0])) in ('not available','n/a','none','unknown'):count[f+':na']+=1;continue
     t[f]=m8.gold_val(v[0],f);count[f+':parsed']+=t[f] is not None;count[f+':unparsed']+=t[f] is None
    if any(v is not None for v in t.values()):items.append(t)
   targets[k]=items
 assert len(targets)==n
 seal=dict(source_sha=m6.SHA,selection=m6.digest([r['id'] for r in chosen]),labels=m6.digest([targets[r['id']] for r in chosen]),excluded=90,remaining_after=58-n,n=n,audit=dict(count))
 pp=private/'transfer-seal.json'
 if pp.exists():assert json.loads(pp.read_text())==seal
 else:pp.write_text(m6.canon(seal)+'\n')
 p=private/'transfer.json'
 if p.exists():
  out=json.loads(p.read_text());assert [r['key'] for r in out]==[m6.H(r['id']) for r in chosen] and [r['gold'] for r in out]==[targets[r['id']] for r in chosen]
  return out,seal
 z,entries=m6.image_map(folder);out=[]
 with z:
  for r in chosen:
   with Image.open(BytesIO(z.read(entries[r['id']]))) as im:v,a=m10.acquire(im,tess,'ara+eng')
   out.append(dict(key=m6.H(r['id']),gold=targets[r['id']],views=v,acquisition=a))
   if len(out)%4==0:print('ReceiptQA',len(out),'/',n,file=sys.stderr,flush=True)
 p.write_text(m6.canon(out)+'\n');return out,seal
def eval_set(rows,mats,models,role,cuts,policy,fields=FIELDS,limit=None,comparators=None):
 bas=[baseline(r,role,cuts) for r in rows];bb={k:[p[k] for p in bas] for k in ('m8','m9','m10')}
 chosen=pred(mats,models,*policy)
 result={k:m8.metrics(rows,p,fields,limit) for k,p in bb.items()}
 result['fusion']=m8.metrics(rows,chosen,fields,limit)
 result['fusion_without_arithmetic']=m8.metrics(rows,pred(mats,models,policy[0],policy[1],0.),fields,limit)
 if comparators:
  result['dev_frozen_comparators']={k:m8.metrics(rows,pred(mats,models,*cfg),fields,limit) for k,cfg in comparators.items()}
 result['paired_vs_m10']=paired(rows,bb['m10'],chosen,fields,limit)
 result['bootstrap_vs_m10']=bootstrap(rows,bb['m10'],chosen,fields,limit)
 result['fused_pool_reach']=pool_reach(rows,mats,fields,limit)
 result['arithmetic']=dict(triples=sum(x['arithmetic']!=0 for pr in chosen for x in pr),consistent=sum(x['arithmetic']==1 for pr in chosen for x in pr),inconsistent=sum(x['arithmetic']==-1 for pr in chosen for x in pr))
 # Each emitted field has source observation evidence and normalized role value; no inference.
 result['evidence_fields']=sum(len(x['evidence']) for pr in chosen for x in pr)
 assert result['evidence_fields']==sum(sum(v is not None for v in x['value'].values()) for pr in chosen for x in pr)
 result['record_gate']={str(t):m8.metrics(rows,[p if m9.confidence(p)>=t else [] for p in chosen],fields,limit)['record'] for t in (.0,.4,.6,.8,.95)}
 result['reach']=m8.reach(rows,tuple(v for v in m10.VIEWS if all(v in r['views'] for r in rows)),fields,limit)
 return result
def run(old,new,m8p,m9p,m10p,private,tess,external):
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 held,seal=freeze(old,new)
 assert seal['m8']==json.loads((m8p/'seal.json').read_text())['selection'];assert seal['m9']==json.loads((m9p/'seal.json').read_text())['selection']
 ms=json.loads((m10p/'seal.json').read_text());assert {k:v for k,v in seal['m10'].items() if k!='aborted'}==ms['selection'] and seal['m10']['aborted']==ms['aborted_held_selection']
 private.mkdir(exist_ok=True);p=private/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 tr=json.loads((m8p/'train.json').read_text());assert m6.digest([r['key'] for r in tr])==seal['m8']['train']
 role=m8.fit(tr,'linear');cuts=json.loads((m8p/'policy.json').read_text())['chosen']['field_specific'][2]
 # Stacking rank learned only on previous development sets, not token-role training data or earlier held.
 dev8=json.loads((m8p/'dev.json').read_text());dev9=json.loads((m9p/'dev.json').read_text());cal=json.loads((m10p/'dev.json').read_text())
 for r,tag in [(dev8,'m8'),(dev9,'m9'),(cal,'m10')]:assert m6.digest([x['key'] for x in r])==seal[tag]['dev']
 train=dev8+dev9;tm=[matrices(r,role) for r in train];models,audit=fit(train,tm);cm=[matrices(r,role) for r in cal]
 grid=[]
 for mode in ('heuristic','learned'):
  for cut in (.25,.35,.45,.55,.65):
   for bonus in (0.,.08,.16):
    pp=pred(cm,models,mode,cut,bonus);grid.append((mode,cut,bonus,m8.metrics(cal,pp)))
 chosen=max(grid,key=lambda a:(a[3]['macro_f1'],a[3]['tuple_metrics']['full_tuple_f1'],-a[2],a[0],a[1]))
 config=list(chosen[:3]);base=m8.metrics(cal,[baseline(r,role,cuts)['m10'] for r in cal])
 policy=dict(config=config,dev=chosen[3],dev_m10=base,grid=[dict(config=list(a[:3]),metrics=a[3]) for a in grid])
 p=private/'policy.json'
 if p.exists():assert json.loads(p.read_text())==policy
 else:p.write_text(m6.canon(policy)+'\n')
 print('frozen',config,'dev macro',policy['dev']['macro_f1'],'M10',base['macro_f1'],file=sys.stderr,flush=True)
 test=m10.cache(held,new,tess,private/'test.json');tmat=[matrices(r,role) for r in test]
 comparators={mode:list(max((a for a in grid if a[0]==mode),key=lambda a:(a[3]['macro_f1'],a[3]['tuple_metrics']['full_tuple_f1'],-a[2],a[0],a[1]))[:3]) for mode in ('heuristic','learned')}
 cp=private/'comparison-seal.json'
 if cp.exists():assert json.loads(cp.read_text())==comparators
 else:cp.write_text(m6.canon(comparators)+'\n')
 actual=eval_set(test,tmat,models,role,cuts,config,comparators=comparators)
 ext,exseal=receiptqa(external,private,tess);em=[matrices(r,role) for r in ext];transfer=eval_set(ext,em,models,role,cuts,config,('name','qty','price'),4,comparators)
 return dict(seal=seal,policy=policy,training=audit,comparators=comparators,learned_fields=sorted(models),cord=actual,transfer=dict(seal=exseal,metrics=transfer),
    ocr_mean_sec={'cord':statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r in test),'ReceiptQA':statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r in ext)})
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
