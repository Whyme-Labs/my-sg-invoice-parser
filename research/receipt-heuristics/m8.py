"""Line-item KIE on actual OCR, field-specific token roles, printed-only reconstruction."""
from pathlib import Path
from decimal import Decimal,InvalidOperation
from io import BytesIO
import collections as C, sys,json,re,math,time,statistics,zipfile,pickle
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import beta
import benchmark as b
import m6,m7
from receipt import geometry,norm
from m5 import money
FILES={'train-00002-of-00004-688fe1305a55e5cc.parquet':'591e2db8fe8b1d364b054f46e8c375b7f00e72578914ba46a573b6858162cab2',
'train-00003-of-00004-2d0cd200555ed7fd.parquet':'1ffd9de8d6fbcee7630fd4cdfedff05b9b7fabc0fae4fc17557c5fe7cf178748'}
FIELDS=('name','qty','unit','price')
CAT={'menu.nm':'name','menu.cnt':'qty','menu.unitprice':'unit','menu.price':'price'}
SOURCE={'name':'nm','qty':'cnt','unit':'unitprice','price':'price'}
SEED='receipt-m8-lineitems-v1'
SUMMARY=re.compile(r'(?i)\b(?:sub\s*total|grand\s*total|total|tax|pajak|ppn|pb1|cash|tunai|change|kembali|discount|disc|service|payment|receipt|invoice|date|time|tel|phone|alamat|thank|terima\s+kasih|balance|card|qty|quantity|items)\b|(?:اجمالي|المجموع|ضريبة|خصم|فاتورة|الإجمالي)')
AR=re.compile('[\u0600-\u06ff]')
def name(s):
 if not isinstance(s,str):return None
 t=' '.join(re.findall(r'\w+',norm(s),re.UNICODE))
 return t if any(c.isalpha() for c in t) else None
def qty(s):
 if not isinstance(s,str):return None
 t=norm(m6.digits(s));t=re.sub(r'^(?:x|×)\s*|\s*(?:x|×|pcs?|ea)$','',t).strip()
 if not re.fullmatch(r'\d+(?:[.,]\d{1,2})?',t):return None
 v=float(t.replace(',','.'))
 return int(round(v*100)) if 0<v<=1000 else None
def val(s,f):return name(s) if f=='name' else qty(s) if f=='qty' else m6.qmoney(s)
def gold_val(s,f):
 # Published human QA JSON includes numeric floats for monetary/quantity answers.
 # Convert explicit numeric label only, not OCR candidate text; no rounding of >2 decimal labels.
 if f!='name' and type(s) in (int,float):
  try:
   d=Decimal(str(s))
   if not d.is_finite() or d*100!=(d*100).to_integral_value():return None
   return val(format(d,'.2f'),f)
  except (InvalidOperation,ValueError):return None
 return val(s,f)
def menu(g):
 x=g['gt_parse'].get('menu',[]);x=[x] if isinstance(x,dict) else x
 out=[]
 for r in x:
  if not isinstance(r,dict):continue
  parsed={f:val(r.get(k),f) for f,k in SOURCE.items()}
  if any(v is not None for v in parsed.values()):out.append(parsed)
 return out
def boxes(g):
 w,h=(g['meta']['image_size'][k] for k in ('width','height'));out=[]
 for l in g['valid_line']:
  for t in l['words']:
   q=t['quad'];x=[q[f'x{i}'] for i in (1,2,3,4)];y=[q[f'y{i}'] for i in (1,2,3,4)]
   if max(x)<=min(x) or max(y)<=min(y):continue
   out.append(dict(text=t['text'],box=[min(x)/w,min(y)/h,max(x)/w,max(y)/h],role=CAT.get(l['category'],'other')))
 return out
def load_file(file,source):
 rr=m7.load_rows(file,source)
 labels=pq.read_table(file,columns=['ground_truth']).to_pylist()
 for r,x in zip(rr,labels):
  g=json.loads(x['ground_truth']);r.update(file=file.name,items=menu(g),reference_boxes=boxes(g),
    source_size=[g['meta']['image_size'][k] for k in ('width','height')])
 return rr
def freeze(old,new):
 # Same exact/digit-mask/near-skeleton component policy as M7; all 600 exposed source rows quarantined.
 pool=old+new;parent=list(range(len(pool)))
 def find(i):
  while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,r in enumerate(pool):
  for j in range(i):
   if m7.related(r,pool[j]):parent[find(i)]=find(j)
 by=C.defaultdict(list)
 for i,r in enumerate(pool):by[find(i)].append((i,r))
 eligible=[];quar=0
 for g in by.values():
  fresh=[r for i,r in g if i>=len(old)]
  if any(i<len(old) for i,r in g):quar+=len(fresh)
  elif fresh:eligible.append(min(fresh,key=lambda r:m6.H(SEED+r['key'])))
 eligible.sort(key=lambda r:m6.H(SEED+'family'+r['key']))
 assert len(eligible)>=144
 parts={'train':eligible[:80],'dev':eligible[80:104],'test':eligible[104:144]}
 return parts,dict(seed=SEED,exposed=len(old),new=len(new),quarantined=quar,eligible_components=len(eligible),source_sha=FILES,
  counts={s:len(rr) for s,rr in parts.items()},selection={s:m6.digest([r['key'] for r in rr]) for s,rr in parts.items()},
  labels={s:m6.digest([r['items'] for r in rr]) for s,rr in parts.items()})
def prepare(oldfolder,newfolder):
 old=[]
 for s,sha in b.SHA.items():
  p=next(oldfolder.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;old+=m7.load_rows(p,s)
 p=newfolder/m7.FILE;assert m6.sha_file(p)==m7.SHA;old+=m7.load_rows(p,'m7')
 new=[]
 for f,sha in FILES.items():
  p=newfolder/f;assert m6.sha_file(p)==sha;new+=load_file(p,f)
 return freeze(old,new)
def acquire(rows,newfolder,tess):
 chosen={(r['file'],r['index']):r for r in rows};out={}
 for f in FILES:
  offset=0;want={i:r for (file,i),r in chosen.items() if file==f}
  if not want:continue
  for batch in pq.ParquetFile(newfolder/f).iter_batches(batch_size=4,columns=['image']):
   for i,x in enumerate(batch.to_pylist()):
    r=want.get(offset+i)
    if r is None:continue
    with Image.open(BytesIO(x['image']['bytes'])) as im:
     v=m7.observe(im,tess)
    out[r['key']]=dict(key=r['key'],gold=r['items'],views=v,reference_boxes=r['reference_boxes'],source_size=r['source_size'])
    if len(out)%8==0:print('observed',len(out),'/',len(rows),file=sys.stderr,flush=True)
   offset+=batch.num_rows
 assert len(out)==len(rows)
 return [out[r['key']] for r in rows]
def intersection(a,b):
 return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def area(a):return max(0,a[2]-a[0])*max(0,a[3]-a[1])
def align(tok,size,ref):
 # Labels assigned using geometry only; skip ambiguous overlap and unmatched actual OCR.
 w,h=size;a=[tok[1]/w,tok[2]/h,tok[3]/w,tok[4]/h];ar=area(a)
 if ar<=0:return None
 votes=C.defaultdict(float)
 for r in ref:
  v=intersection(a,r['box'])
  # A small reference box fully inside a long OCR box can contribute label evidence.
  if v>=.20*ar or v>=.50*area(r['box']) and v>=.08*ar:votes[r['role']]+=v
 rr=sorted(votes.items(),key=lambda p:(-p[1],p[0]))
 if not rr or rr[0][1]/ar<.45:return None
 if len(rr)>1 and rr[1][1]/ar>.20:return None
 return rr[0][0]
def tokshape(s):
 t=m6.digits(s)
 return dict(alpha=sum(c.isalpha() for c in t)/max(1,len(t)),digit=sum(c.isdigit() for c in t)/max(1,len(t)),
   len=min(len(t),24)/24,has_sep=float(bool(re.search('[,.]',t))),has_x=float(bool(re.search(r'[x×]$',t))),
   has_currency=float(bool(re.search(r'(?i)(?:rp|rm|idr|egp|\$|€|£)',t))),
   qty_parse=float(qty(t) is not None),money_parse=float(m6.qmoney(t) is not None),
   ar=float(bool(AR.search(t))),summary=float(bool(SUMMARY.search(t))))
def row_features(rows,i,j,size):
 row=rows[i];t=row[j];w,h=size;s=t[0];num=[k for k,v in enumerate(row) if m6.qmoney(v[0]) is not None];rh=max(1,t[4]-t[2])
 text=' '.join(v[0] for v in row)
 f=tokshape(s)
 f.update(x=(t[1]+t[3])/2/w,y=(t[2]+t[4])/2/h,width=(t[3]-t[1])/w,height=(t[4]-t[2])/h,
  row_fraction=i/max(1,len(rows)-1),token_fraction=j/max(1,len(row)-1),num_count=min(len(num),8)/8,
  row_len=min(len(row),16)/16,leftmost_num=float(bool(num) and j==num[0]),rightmost_num=float(bool(num) and j==num[-1]),
  numeric_before=sum(k<j for k in num)/max(1,len(num)),numeric_after=sum(k>j for k in num)/max(1,len(num)),
  row_alpha=float(any(c.isalpha() for c in text)),row_summary=float(bool(SUMMARY.search(text))),
  gap_left=max(0,t[1]-row[j-1][3])/w if j else 0.,gap_right=max(0,row[j+1][1]-t[3])/w if j+1<len(row) else 0.,
  before_summary=float(i>0 and bool(SUMMARY.search(' '.join(v[0] for v in rows[i-1])))),
  after_summary=float(i+1<len(rows) and bool(SUMMARY.search(' '.join(v[0] for v in rows[i+1])))))
 # Relative position evidence across rows: repeated numeric columns.
 f['aligned_numeric']=sum(any(m6.qmoney(v[0]) is not None and abs((v[1]+v[3]-t[1]-t[3])/2/w)<.035 for v in r) for r in rows)/max(1,len(rows))
 for rel,k in [('left',j-1),('right',j+1)]:
  if 0<=k<len(row):
   f.update({rel+':'+a:v for a,v in tokshape(row[k][0]).items()})
 f['word:'+re.sub(r'\d','D',s)]=1.
 for v in re.findall(r'[a-z]{2,}',text):f['rowword:'+v]=1.
 for rel,ii in [('prev',i-1),('next',i+1)]:
  if 0<=ii<len(rows):
   for v in re.findall(r'[a-z]{2,}',' '.join(v[0] for v in rows[ii])):f[rel+'word:'+v]=1.
 return f
def observations(record,view,supervised=False):
 v=record['views'][view];rows=geometry(v['words']);size=v['size'];out=[]
 for i,row in enumerate(rows):
  vals=[]
  for j,t in enumerate(row):
   f=row_features(rows,i,j,size)
   y=align(t,size,record['reference_boxes']) if supervised else None
   vals.append((t,f,y))
  out.append(vals)
 return out
def structural(f):return {k:v for k,v in f.items() if not k.startswith(('word:','rowword:','prevword:','nextword:'))}
def fit(rows,kind):
 X=[];Y=[];audit=C.Counter()
 for r in rows:
  for view in ('block','sparse'):
   w,h=r['source_size'];vw,vh=r['views'][view]['size']
   if abs(math.log((w/h)/(vw/vh)))>.08:audit['aspect_mismatch_views']+=1;continue
   for row in observations(r,view,True):
    for _,f,y in row:
     audit['tokens']+=1
     if y is None:audit['unaligned']+=1;continue
     X.append(f if kind=='linear' else structural(f));Y.append(y);audit[y]+=1
 assert set(FIELDS)<=set(Y) and 'other' in Y
 vec=DictVectorizer(sparse=kind=='linear');X=vec.fit_transform(X)
 if kind=='linear':model=LogisticRegression(C=.5,class_weight='balanced',max_iter=500,random_state=17).fit(X,Y)
 else:model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=2.,class_weight='balanced',random_state=17,early_stopping=False).fit(X,Y)
 return kind,vec,model,dict(audit)
def probs(record,view,models):
 obs=observations(record,view);f=[x[1] for row in obs for x in row]
 if not f:return obs,{}
 out={}
 for kind,(k,vec,m,_) in models.items():
  z=vec.transform(f if k=='linear' else [structural(q) for q in f]);pp=m.predict_proba(z)
  out[kind]=[{str(c):float(v) for c,v in zip(m.classes_,p)} for p in pp]
 return obs,out
def reconstruct(obs,scores,mode,cut,link=False):
 # Only actual observed tokens are copied. No quantity=1 imputation and no arithmetic-derived prices.
 lines=[];offset=0
 for i,row in enumerate(obs):
  text=' '.join(t[0] for t,_,_ in row);has_summary=bool(SUMMARY.search(text))
  assigned=C.defaultdict(list);raw=[t[0] for t,_,_ in row]
  if mode=='hand':
   nums=[(j,s) for j,s in enumerate(raw) if m6.qmoney(s) is not None]
   words=[(j,x) for j,x in enumerate(raw) if any(c.isalpha() for c in x) and m6.qmoney(x) is None and qty(x) is None]
   if not has_summary and nums and words:
    assigned['name']=[(j,x,1.) for j,x in words]
    j,x=nums[-1];assigned['price']=[(j,x,1.)]
    if len(nums)>1:
     j,x=nums[0]
     if qty(x) is not None and qty(x)<=10000:assigned['qty']=[(j,x,1.)]
    if len(nums)>2:
     j,x=nums[-2];assigned['unit']=[(j,x,1.)]
  elif scores:
   for j,(t,_,_) in enumerate(row):
    p=scores[offset+j];role=max(p,key=lambda k:(p[k],k));conf=p[role]
    threshold=cut.get(role,1.) if isinstance(cut,dict) else cut
    if role in FIELDS and conf>=threshold and val(t[0],role) is not None:assigned[role].append((j,t[0],conf))
  offset+=len(row)
  result={f:None for f in FIELDS};evidence={}
  if assigned['name']:
   parts=sorted(assigned['name']);s=[q[1] for q in parts]
   if sum(len(AR.findall(x)) for x in s)>sum(len(re.findall('[a-z]',x)) for x in s):s=s[::-1]
   result['name']=name(' '.join(s));evidence['name']=min(x[2] for x in parts)
  for f in FIELDS[1:]:
   if assigned[f]:
    j,s,c=max(assigned[f],key=lambda a:(a[2],a[0]));result[f]=val(s,f);evidence[f]=c
  if any(v is not None for v in result.values()):
   lines.append(dict(index=i,value=result,confidence=evidence,summary=has_summary))
 # Link only adjacent observed numeric-only line to preceding named line without conflicting fields.
 if link:
  merged=[]
  for r in lines:
   if merged and r['index']==merged[-1]['index']+1 and not r['summary'] and r['value']['name'] is None and merged[-1]['value']['name'] is not None and all(merged[-1]['value'][f] is None for f in FIELDS[1:] if r['value'][f] is not None):
    for f in FIELDS[1:]:
     if r['value'][f] is not None:
      merged[-1]['value'][f]=r['value'][f];merged[-1]['confidence'][f]=r['confidence'][f]
    merged[-1]['index']=r['index']
   else:merged.append(r)
  lines=merged
 # Item rows require a printed name and at least one monetary/qty field; avoids footer numeric hallucinations.
 return [r for r in lines if r['value']['name'] is not None and any(r['value'][f] is not None for f in FIELDS[1:])]
def blend(a,b,w):return [{k:(1-w)*x[k]+w*y[k] for k in x} for x,y in zip(a,b)]
def pred(record,variants,view,model,key,cut,link):
 obs,sc=variants[view]
 if key=='hand':score=[]
 elif key=='linear' or key=='tree':score=sc.get(key,[])
 else:score=blend(sc.get('linear',[]),sc.get('tree',[]),.5)
 return reconstruct(obs,score,key,cut,link)
def metrics(rows,preds,fields=FIELDS,limit=None):
 c={f:C.Counter() for f in fields};tu=C.Counter();rec=C.Counter()
 for r,pr in zip(rows,preds):
  gold=r['gold'];vv=[z['value'] for z in pr]
  if limit is not None:gold=gold[:limit];vv=vv[:limit]
  for f,k in c.items():
   g=C.Counter(x[f] for x in gold if x[f] is not None);p=C.Counter(x[f] for x in vv if x[f] is not None)
   k['gold']+=sum(g.values());k['pred']+=sum(p.values());k['correct']+=sum((g&p).values())
   unmatched=sum((p-g).values());k['wrong_or_unlabeled']+=unmatched;k['missed']+=sum((g-p).values())
   k['output_without_any_field_label']+=unmatched if not g else 0
   k['unmatched_when_field_labeled']+=unmatched if g else 0
  # Same-record name+line price pair multiset; full field tuples exact under normalized contract.
  pair=lambda x:(x['name'],x['price'])
  gp=C.Counter(pair(x) for x in gold if all(v is not None for v in pair(x)));pp=C.Counter(pair(x) for x in vv if all(v is not None for v in pair(x)))
  gt=C.Counter(tuple(x[f] for f in fields) for x in gold);pt=C.Counter(tuple(x[f] for f in fields) for x in vv)
  tu['gold_pairs']+=sum(gp.values());tu['pred_pairs']+=sum(pp.values());tu['correct_pairs']+=sum((gp&pp).values())
  tu['gold_tuples']+=sum(gt.values());tu['pred_tuples']+=sum(pt.values());tu['correct_tuples']+=sum((gt&pt).values())
  rec['n']+=1;rec['exact_record']+=gt==pt
  rec['accepted_records']+=bool(vv);rec['wrong_record']+=bool(vv) and gt!=pt
 out={}
 for f,k in c.items():
  n=k['pred'];err=n-k['correct'];out[f]=dict(k,f1=2*k['correct']/max(1,k['gold']+n),
   precision=k['correct']/max(1,n),recall=k['correct']/max(1,k['gold']))
 n=rec['accepted_records'];e=rec['wrong_record']
 return dict(fields=out,macro_f1=float(np.mean([x['f1'] for x in out.values()])),tuple_metrics=dict(tu,
  pair_f1=2*tu['correct_pairs']/max(1,tu['gold_pairs']+tu['pred_pairs']),
  full_tuple_f1=2*tu['correct_tuples']/max(1,tu['gold_tuples']+tu['pred_tuples'])),
  record=dict(rec,error_upper95=float(beta.ppf(.95,e+1,n-e)) if e<n else 1.))
def reach(rows,views,fields=FIELDS,limit=None):
 # Unranked lexical candidate existence as independent upper-bound diagnostic.
 counts={f:C.Counter() for f in fields}
 for r in rows:
  bag={f:set() for f in fields}
  for v in views:
   obs=observations(r,v)
   for row in obs:
    tt=[t[0] for t,_,_ in row]
    # All adjacent text spans up to 12 words for name (both OCR reading orders), single observed numeric token.
    for i,x in enumerate(tt):
     for f in fields:
      if f!='name':
       z=val(x,f)
       if z is not None:bag[f].add(z)
     if 'name' in fields:
      for j in range(i+1,min(len(tt),i+12)+1):
       for seq in (tt[i:j],tt[i:j][::-1]):
        z=name(' '.join(seq))
        if z is not None:bag['name'].add(z)
  for f,k in counts.items():
   labels=[x[f] for x in (r['gold'][:limit] if limit is not None else r['gold']) if x[f] is not None]
   k['gold']+=len(labels);k['reachable']+=sum(z in bag[f] for z in labels)
 return {f:dict(v) for f,v in counts.items()}
def predict_all(rows,models):
 return [{v:probs(r,v,models) for v in ('block','sparse')} for r in rows]
def evaluate_grid(rows,cache,models,choice=None,fields=FIELDS,limit=None):
 configs=[('block','hand',.0,False)]
 configs += [(v,k,c,l) for v in ('block','sparse') for k in ('linear','tree','mix') for c in (.45,.65,.8,.95) for l in (False,True)]
 if choice is not None:configs=[tuple(x) for x in choice]
 results={}
 for cfg in configs:
  v,k,c,l=cfg;ps=[pred(r,cc,v,models,k,c,l) for r,cc in zip(rows,cache)]
  results[repr(cfg)]=dict(config=list(cfg),metrics=metrics(rows,ps,fields,limit))
 return results
def transfer(folder,private,tess):
 # Same source research-only; exclude all previous M6 and M7 selected normalized merchant groups.
 rows,audit=m6.read_labels(folder);by=C.defaultdict(list)
 for r in rows:
  if r['family'] and r['target']['total_price'] is not None:by[r['family']].append(r)
 m6old=sorted(by,key=lambda f:m6.H(m6.SEED+'family'+f))[:48]
 m7old=sorted(set(by)-set(m6old),key=lambda f:m6.H(m7.SEED+'transfer'+f))[:24]
 new=sorted(set(by)-set(m6old)-set(m7old),key=lambda f:m6.H(SEED+'transfer'+f))[:18]
 chosen=[min(by[f],key=lambda r:m6.H(SEED+r['id'])) for f in new]
 assert len(chosen)==18 and not set(new)&(set(m6old)|set(m7old))
 questions={f:lambda i:None for f in ('name','qty','price')}
 questions['name']=lambda i:f'what is the name of item {i}?'
 questions['qty']=lambda i:f'what is the quantity of item {i} ?'
 questions['price']=lambda i:f'what is the total price of item {i} ?'
 targets={};label_audit=C.Counter()
 with zipfile.ZipFile(folder/'test_label.zip') as z:
  for member in z.infolist():
   key=Path(member.filename).stem
   if not member.filename.endswith('.json') or key not in {r['id'] for r in chosen}:continue
   h=C.defaultdict(list)
   for x in json.loads(z.read(member)):
    if x['source']=='Human':h[norm(x['question'])].append(x['answer'])
   items=[]
   for i in range(1,5):
    row={f:None for f in FIELDS}
    for f,fn in questions.items():
     vv=h[fn(i)]
     if len(vv)==1:
      label_audit[f+':type:'+type(vv[0]).__name__]+=1
      if norm(str(vv[0])) in ('not available','n/a','none','unknown'):label_audit[f+':explicit_na']+=1
      else:
       row[f]=gold_val(vv[0],f);label_audit[f+':parsed']+=row[f] is not None
       label_audit[f+':unparsed']+=row[f] is None
    if any(v is not None for v in row.values()):items.append(row)
   targets[key]=items
 assert len(targets)==len(chosen)
 seal=dict(n=len(chosen),excluded_groups=len(m6old)+len(m7old),selection=m6.digest([r['id'] for r in chosen]),
  labels=m6.digest([targets[r['id']] for r in chosen]),source_sha=m6.SHA,label_audit=dict(label_audit))
 p=private/'transfer-seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 cache=private/'transfer.json'
 if cache.exists():
  out=json.loads(cache.read_text());assert [r['key'] for r in out]==[m6.H(r['id']) for r in chosen]
  assert [r['gold'] for r in out]==[targets[r['id']] for r in chosen]
  return out,seal
 legacy=private/'transfer-invalid-numeric-labels.json'
 if legacy.exists():
  out=json.loads(legacy.read_text());assert [r['key'] for r in out]==[m6.H(r['id']) for r in chosen]
  for a,b in zip(out,chosen):a['gold']=targets[b['id']]
  cache.write_text(m6.canon(out)+'\n');return out,seal
 z,entries=m6.image_map(folder);out=[]
 with z:
  for r in chosen:
   with Image.open(BytesIO(z.read(entries[r['id']]))) as im:v=m7.observe(im,tess,'ara+eng')
   out.append(dict(key=m6.H(r['id']),gold=targets[r['id']],views=v))
   if len(out)%6==0:print('transfer',len(out),'/',len(chosen),file=sys.stderr,flush=True)
 cache.write_text(m6.canon(out)+'\n');return out,seal
def run(old,new,private,tess,external=None):
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 parts,seal=prepare(old,new);private.mkdir(exist_ok=True,parents=True);p=private/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 def cache(s):
  p=private/(s+'.json')
  if p.exists():
   r=json.loads(p.read_text());assert [x['key'] for x in r]==[x['key'] for x in parts[s]] and [x['gold'] for x in r]==[x['items'] for x in parts[s]];return r
  r=acquire(parts[s],new,tess);p.write_text(m6.canon(r)+'\n');return r
 train,dev=cache('train'),cache('dev')
 models={k:fit(train,k) for k in ('linear','tree')};dc=predict_all(dev,models)
 res=evaluate_grid(dev,dc,models)
 # Freeze family-level dev winner separately per model, vs handcrafted; no held tuning.
 chosen={}
 for k in ('hand','linear','tree','mix'):
  vals=[x for x in res.values() if x['config'][1]==k]
  chosen[k]=max(vals,key=lambda x:(x['metrics']['macro_f1'],x['metrics']['tuple_metrics']['pair_f1'],x['config'][2],str(x['config'])))
 champ=max(('linear','tree','mix'),key=lambda k:chosen[k]['metrics']['macro_f1'])
 base=chosen[champ]['config'];v,k,c,l=base;cuts={f:c for f in FIELDS}
 # Coordinate search of role-specific thresholds: one role at a time, observe only development records.
 for f in FIELDS:
  options=[]
  for t in (.35,.45,.55,.65,.8,.95):
   cc=dict(cuts);cc[f]=t;cfg=[v,k,cc,l]
   report=next(iter(evaluate_grid(dev,dc,models,[cfg]).values()))
   metric=report['metrics']
   options.append((metric['macro_f1'],metric['tuple_metrics']['pair_f1'],metric['fields'][f]['f1'],t,report))
  _,_,_,_,best=max(options,key=lambda z:z[:4]);cuts=dict(best['config'][2])
 chosen['field_specific']=next(iter(evaluate_grid(dev,dc,models,[[v,k,cuts,l]]).values()))
 policy=dict(chosen={k:x['config'] for k,x in chosen.items()},champion=champ,
  field_specific_dev_preferred=chosen['field_specific']['metrics']['macro_f1']>chosen[champ]['metrics']['macro_f1'])
 p=private/'policy.json'
 if p.exists():assert json.loads(p.read_text())==policy
 else:p.write_text(m6.canon(policy)+'\n')
 test=cache('test');tc=predict_all(test,models)
 tr=evaluate_grid(test,tc,models,list(policy['chosen'].values()))
 strict=evaluate_grid(test,tc,models,[[chosen[champ]['config'][0],champ,.95,chosen[champ]['config'][3]]])
 result=dict(seal=seal,model_pickle_bytes={k:len(pickle.dumps(v[:3],protocol=5)) for k,v in models.items()},training={k:v[-1] for k,v in models.items()},policy=policy,dev=chosen,test=tr,strict95=strict,
  reach={v:reach(test,[v]) for v in ('block','sparse')},combined_reach=reach(test,('block','sparse')),
  ocr=dict(held_mean_sec=statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r in test),
           failed=sum(v['failed'] for s in [train,dev,test] for r in s for v in r['views'].values())))
 if external:
  rows,ts=transfer(external,private,tess);cc=predict_all(rows,models);fields=('name','qty','price')
  result['transfer']=dict(seal=ts,variants=evaluate_grid(rows,cc,models,list(policy['chosen'].values()),fields,4),
    reach=reach(rows,('block','sparse'),fields,4),ocr_mean_sec=statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r in rows),
    failed=sum(v['failed'] for r in rows for v in r['views'].values()))
 return result
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
