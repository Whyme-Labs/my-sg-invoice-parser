"""WildReceipt held diagnostic, no training or runtime LLM. Aggregate-only output."""
import collections as C, hashlib, io, json, math, os, random, re, statistics, subprocess, sys, tarfile, tempfile, unicodedata
from pathlib import Path
from PIL import Image,ImageOps
import pyarrow.parquet as pq
ROOT=Path(os.environ.get('M28_ROOT',Path(__file__).resolve().parent.parent))
PRIVATE=ROOT/'receipt-m28-work/private'
ARCHIVE=ROOT/'receipt-wildreceipt-private/wildreceipt.tar'
PRIVATE.mkdir(parents=True,exist_ok=True)
SEED='wildreceipt-m28-2027-01-02'
ROLES=(11,13,15,17,19,23)
NAMES=dict(zip(ROLES,['item','quantity','price','subtotal','tax','total']))
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def fp(data):
 raw=sha(data)
 try:
  with Image.open(io.BytesIO(data)) as im:
   if im.width*im.height>60000000:return raw,None,None
   im.draft('L',(64,64));im=ImageOps.exif_transpose(im)
   a=math.log(im.width/im.height);h=0
   v=list(im.convert('L').resize((9,8),Image.Resampling.LANCZOS).getdata())
   for y in range(8):
    for x in range(8):h=(h<<1)|(v[y*9+x]>v[y*9+x+1])
   v=list(im.convert('L').resize((8,9),Image.Resampling.LANCZOS).getdata())
   for y in range(8):
    for x in range(8):h=(h<<1)|(v[y*8+x]>v[(y+1)*8+x])
   return raw,h,a
 except (ValueError,OSError):return raw,None,None
def bands(h):
 for i in range(7):yield i,(h>>(18*i))&((1<<(18 if i<6 else 20))-1)
def near(a,b):return a[1] is not None and b[1] is not None and abs(a[2]-b[2])<=.08 and (a[1]^b[1]).bit_count()<=6
def textnorm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if not c.isspace())
def file_sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(row):return norm(' '.join(a['text'] for a in row['annotations'] if a['label']==1))
def seal(t,train,test):
 assert file_sha(ARCHIVE)=='f47646e16033d95c85a0b3a180a39d90cc354a729e51a280211b2fe7cae532bd'
 rows=train+test; cache=PRIVATE/'fingerprints.json'
 if cache.exists():f=json.loads(cache.read_text())
 else:
  f=[fp(t.extractfile('wildreceipt/'+r['file_name']).read()) for r in rows];cache.write_text(canon(f))
 prior={}
 for k in ('cord','korie','rq','rb'):
  prior[k]=[x[1:] for x in json.loads((ROOT/'receipt-m15-private'/f'{k}-fp.json').read_text())]
 sc=PRIVATE/'sroie-fp.json'
 if sc.exists():prior['sroie']=json.loads(sc.read_text())
 else:
  s=[]
  for p in sorted((ROOT/'receipt-sroie-private').glob('*.parquet')):
   for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['image']):
    s.extend(fp(r['image']['bytes']) for r in batch.to_pylist())
  prior['sroie']=s;sc.write_text(canon(s))
 n=len(rows);par=list(range(n));flags=set();counts=C.Counter();idx=C.defaultdict(list);exact=C.defaultdict(list);allf=[]
 def find(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 def join(i,j):par[find(i)]=find(j)
 stores={}
 for i,r in enumerate(rows):
  k=store(r)
  if k:
   if k in stores:join(i,stores[k])
   else:stores[k]=i
 def add(x,kind,i):
  cand=set(exact[x[0]])
  if x[1] is not None:
   for b in bands(x[1]):cand.update(idx[b])
  if i is not None:
   for j in cand:
    y,k,ii=allf[j]
    if x[0]!=y[0] and not near(x,y):continue
    counts['matches_'+k]+=1
    if i>=len(train):counts['test_matches_'+k]+=1
    if ii is None:flags.add(i)
    else:join(i,ii)
  j=len(allf);allf.append((x,kind,i));exact[x[0]].append(j)
  if x[1] is not None:
   for b in bands(x[1]):idx[b].append(j)
 for k,values in prior.items():
  for x in values:add(x,k,None)
 for i,x in enumerate(f):add(x,'train' if i<len(train) else 'test',i)
 groups=C.defaultdict(list)
 for i in range(n):groups[find(i)].append(i)
 eligible=[];counts['test_components']=0
 counts['direct_test_cross_prior']=sum(i>=len(train) for i in flags)
 for g in groups.values():
  ts=[i for i in g if i>=len(train)]
  if not ts:continue
  counts['test_components']+=1
  if any(i<len(train) or i in flags or f[i][1] is None for i in g):
   counts['quarantined_test_rows']+=len(ts);continue
  # Keep records with at least one target label; labels only determine eligibility.
  ts=[i for i in ts if any(a['label'] in ROLES for a in rows[i]['annotations'])]
  if ts:eligible.append(min(ts,key=lambda i:sha((SEED+rows[i]['file_name']).encode())))
 eligible.sort(key=lambda i:sha((SEED+'ocr'+rows[i]['file_name']).encode()))
 ids=[i-len(train) for i in eligible];ocr=ids[:48]
 summary={'source_sha':file_sha(ARCHIVE),'train':len(train),'test':len(test),'prior_images':{k:len(v) for k,v in prior.items()},'audit':dict(counts),'reference_families':len(ids),'ocr_families':len(ocr),'seal':sha(canon([ids,ocr]).encode())}
 return ids,ocr,summary

def box(a):
 p=a['box'];return (min(p[::2]),min(p[1::2]),max(p[::2]),max(p[1::2]))
def make(s,b):return {'text':s,'box':b}
def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def row_near(a,b):
 h=max(1,a[3]-a[1],b[3]-b[1]);return abs(center(a)[1]-center(b)[1])<.70*h
MONEY=re.compile(r'^\s*[$£€¥฿RpRM]*\s*[-+]?\d{1,7}(?:[.,]\d{3})*[.,]\d{2}\s*$',re.I)
INT=re.compile(r'^\s*\d{1,3}(?:\s*[xX])?\s*$')
KEYS=[(17,re.compile(r'\b(?:sub\s*total|net\s*amount|sub-total)\b',re.I)),(19,re.compile(r'\b(?:tax|vat|gst|sst|hst)\b',re.I)),(23,re.compile(r'\b(?:grand\s*total|total|amount\s*due|balance\s*due)\b',re.I))]
OTHER=re.compile(r'\b(?:change|cash|tender|paid|discount|saving|tip|card|credit|visa|mastercard|tel|phone|date|time|receipt|invoice|transaction|order|address|cashier|thank|welcome|member|qty|quantity|price|item|description)\b',re.I)
def key(s):
 for k,pat in KEYS:
  if pat.search(s):return k
 return 0
def classify(xs,w,h,variant):
 out=[0]*len(xs)
 for i,a in enumerate(xs):
  s,b=a['text'],a['box'];x,y=center(b);y/=max(h,1);x/=max(w,1)
  if key(s) or OTHER.search(s):continue
  money=bool(MONEY.fullmatch(s));integer=bool(INT.fullmatch(s))
  peers=[(j,z) for j,z in enumerate(xs) if i!=j and row_near(b,z['box'])]
  if variant=='baseline':
   if money:out[i]=23 if y>.8 else 15
   elif integer:out[i]=13
   elif .22<y<.78 and sum(c.isalpha() for c in s)>=3:out[i]=11
   continue
  if money:
   candidates=[]
   for j,z in peers:
    role=key(z['text'])
    if role and center(z['box'])[0]<center(b)[0]:candidates.append((abs(b[0]-z['box'][2]),role))
   if candidates:out[i]=min(candidates)[1]
   elif any(OTHER.search(z['text']) for j,z in peers):pass
   elif .16<y<.90 and any(sum(c.isalpha() for c in z['text'])>=3 and center(z['box'])[0]<center(b)[0] for j,z in peers):out[i]=15
  elif integer:
   if .16<y<.90 and any(MONEY.fullmatch(z['text']) for j,z in peers) and any(sum(c.isalpha() for c in z['text'])>=3 and not key(z['text']) and not OTHER.search(z['text']) for j,z in peers):out[i]=13
  elif sum(c.isalpha() for c in s)>=3 and .16<y<.90 and any(MONEY.fullmatch(z['text']) and center(z['box'])[0]>center(b)[0] for j,z in peers) and not any(key(z['text']) or OTHER.search(z['text']) for j,z in peers):out[i]=11
 return out
def cell_predictions(xs,w,h):
 # Reconstruct candidate cells WITHOUT annotation geometry or labels.
 groups=[]
 for i in sorted(range(len(xs)),key=lambda i:(center(xs[i]['box'])[1],xs[i]['box'][0])):
  b=xs[i]['box']
  rows=[(abs(center(xs[g[0]]['box'])[1]-center(b)[1]),g) for g in groups if row_near(xs[g[0]]['box'],b)]
  if rows:min(rows,key=lambda x:x[0])[1].append(i)
  else:groups.append([i])
 cells=[];members=[]
 for g in groups:
  parts=[]
  for i in sorted(g,key=lambda i:xs[i]['box'][0]):
   s=xs[i]['text'];b=xs[i]['box']
   if parts:
    j=parts[-1][-1];a=xs[j]['box'];prev=xs[j]['text']
    gap=b[0]-a[2];height=max(1,min(a[3]-a[1],b[3]-b[1]))
    if gap<=.65*height and ((any(c.isalpha() for c in prev) and any(c.isalpha() for c in s) and not INT.fullmatch(s) and not MONEY.fullmatch(s)) or prev in ('$','£','€','¥') and MONEY.fullmatch(s)):
     parts[-1].append(i);continue
   parts.append([i])
  for ids in parts:
   boxes=[xs[i]['box'] for i in ids]
   cells.append(make(' '.join(xs[i]['text'] for i in ids),(min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes))))
   members.append(ids)
 p=classify(cells,w,h,'spatial');out=[0]*len(xs)
 for ids,k in zip(members,p):
  for i in ids:out[i]=k
 return out
def overlap(a,b):
 return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def align(xs,gold):
 # OCR segmentation is independent of gold; gold used solely to score exact group text.
 gathered=C.defaultdict(list)
 for i,a in enumerate(xs):
  b=a['box'];area=max(1,(b[2]-b[0])*(b[3]-b[1]))
  cand=[(overlap(b,g['box'])/area,j) for j,g in enumerate(gold)]
  v,j=max(cand,default=(0,-1))
  if v>=.5:gathered[j].append(i)
 return gathered
def accum_ref(c,gold,pred):
 for g,p in zip(gold,pred):
  k=g['label']
  for role in ROLES:
   if k==role and p==role:c[role][0]+=1
   elif p==role:c[role][1]+=1
   elif k==role:c[role][2]+=1
def accum_ocr(c,gold,xs,pred,assign):
 # Exact normalized source text and role at a gold box, one prediction per gold box.
 used=set()
 for j,g in enumerate(gold):
  ids=sorted(assign.get(j,[]),key=lambda i:(xs[i]['box'][1],xs[i]['box'][0]))
  # All words in the intended box must be acquired.
  # Nonzero role votes must agree; unclassified fragments are allowed.
  s=' '.join(xs[i]['text'] for i in sorted(ids,key=lambda i:xs[i]['box'][0]))
  pset={pred[i] for i in ids if pred[i] in ROLES}
  role=next(iter(pset)) if len(pset)==1 else 0
  k=g['label'];correct=bool(textnorm(s)) and textnorm(s)==textnorm(g['text'])
  if correct and role==k and k in ROLES:c[k][0]+=1
  else:
   if k in ROLES:c[k][2]+=1
   for p in pset:c[p][1]+=1
  used.update(ids)
 for i,p in enumerate(pred):
  if i not in used and p in ROLES:c[p][1]+=1
def metric(c):
 out={}
 for k in ROLES:
  tp,fp,fn=c[k];out[NAMES[k]]={'tp':tp,'fp':fp,'fn':fn,'f1':round(200*tp/max(1,2*tp+fp+fn),3)}
 out['macro_f1']=round(statistics.mean(x['f1'] for x in out.values()),3);return out
def counter():return {k:[0,0,0] for k in ROLES}
def difference(a,b):
 return {k:[x-y for x,y in zip(a[k],b[k])] for k in ROLES}
def sum_counts(rows,sample):
 c=counter()
 for i in sample:
  for k in ROLES:
   for j in range(3):c[k][j]+=rows[i][k][j]
 return c
def ci_pair(a,b):
 assert len(a)==len(b) and len(a)>0
 n=len(a);rng=random.Random(20270102);ds=[]
 for _ in range(500):
  sample=[rng.randrange(n) for _ in range(n)]
  ds.append(metric(sum_counts(b,sample))['macro_f1']-metric(sum_counts(a,sample))['macro_f1'])
 ds.sort()
 return [round(ds[12],3),round(ds[487],3)]

def ocr(data,psm):
 with Image.open(io.BytesIO(data)) as image:
  image=image.convert('L');w,h=image.size
  scale=max(1,min(2.5,1200/max(w,h)));im=image.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'input.png';im.save(p)
   run=subprocess.run(['tesseract',str(p),'stdout','-l','eng','--psm',str(psm),'tsv'],capture_output=True,text=True,timeout=35)
   if run.returncode:raise RuntimeError('OCR failed')
 rows=[]
 for ln in run.stdout.splitlines()[1:]:
  r=ln.split('\t',11)
  if len(r)!=12 or r[0]!='5' or not r[-1].strip():continue
  x,y,bw,bh=map(int,r[6:10]);rows.append(make(r[-1],(x/scale,y/scale,(x+bw)/scale,(y+bh)/scale)))
 return rows,w,h
def main():
 with tarfile.open(ARCHIVE) as t:
  train_data=t.extractfile('wildreceipt/train.txt').read();test_data=t.extractfile('wildreceipt/test.txt').read()
  assert sha(train_data)=='46e532c448e74b9f3d381137b4e40c260b72ab846324ed37700b63eaab965908'
  assert sha(test_data)=='9f75343800ffbf389067212c45cd6934dbe8c29fd9cef9543b8124da78ab49c3'
  train=[json.loads(l) for l in train_data.splitlines()];test=[json.loads(l) for l in test_data.splitlines()]
  assert len(train)==1267 and len(test)==472 and len({r['file_name'] for r in train+test})==1739
  ids,os,summary=seal(t,train,test);print(canon(summary),file=sys.stderr,flush=True)
  ref={v:counter() for v in ['baseline','spatial']};subset={v:counter() for v in ref};actual={f'{p}_{v}':counter() for p in (4,6) for v in (*ref,'spatial_cells')};oracle=C.Counter();failed=C.Counter();ref_rows={v:[] for v in ref};subset_rows={v:[] for v in ref};actual_rows={v:[] for v in actual}
  # No raw OCR outputs stored. All boxes, including non-target roles, enter inference. 
  for i in ids:
   r=test[i];g=[dict(make(a['text'],box(a)),label=a['label']) for a in r['annotations']]
   for v in ref:
    p=classify(g,r['width'],r['height'],v);before={k:list(x) for k,x in ref[v].items()};accum_ref(ref[v],g,p);delta=difference(ref[v],before);ref_rows[v].append(delta)
    if i in os:accum_ref(subset[v],g,p);subset_rows[v].append(delta)
   if i not in os:continue
   data=t.extractfile('wildreceipt/'+r['file_name']).read()
   for psm in (4,6):
    try:xs,w,h=ocr(data,psm)
    except (RuntimeError,subprocess.TimeoutExpired):xs=[];w,h=r['width'],r['height'];failed[psm]+=1
    # annotations recorded in source document dimensions, convert OCR coordinates when differing.
    if (w,h)!=(r['width'],r['height']):
     for x in xs:
      b=x['box'];x['box']=tuple(z*(r['width']/w if k%2==0 else r['height']/h) for k,z in enumerate(b))
    a=align(xs,g)
    for j,z in enumerate(g):
     if z['label'] not in ROLES:continue
     oracle[(psm,'targets')]+=1
     s=' '.join(xs[k]['text'] for k in sorted(a.get(j,[]),key=lambda k:xs[k]['box'][0]))
     if textnorm(s) and textnorm(s)==textnorm(z['text']):oracle[(psm,'exact_acquisition')]+=1
    for v in (*ref,'spatial_cells'):
     k=f'{psm}_{v}';before={j:list(x) for j,x in actual[k].items()}
     pred=cell_predictions(xs,r['width'],r['height']) if v=='spatial_cells' else classify(xs,r['width'],r['height'],v)
     accum_ocr(actual[k],g,xs,pred,a);actual_rows[k].append(difference(actual[k],before))
   print('OCR completed',os.index(i)+1,'/',len(os),file=sys.stderr,flush=True)
  result={'intake':summary,'reference':{v:metric(c) for v,c in ref.items()},'reference_same_subset':{v:metric(c) for v,c in subset.items()},'actual':{v:metric(c) for v,c in actual.items()},'acquisition':{str(p):{k:oracle[(p,k)] for k in ('targets','exact_acquisition')} for p in (4,6)},'ocr_failures':dict(failed),'paired_component_bootstrap_95pct_pp':{'reference_spatial_minus_baseline':ci_pair(ref_rows['baseline'],ref_rows['spatial']),**{str(p)+'_spatial_minus_baseline':ci_pair(actual_rows[f'{p}_baseline'],actual_rows[f'{p}_spatial']) for p in (4,6)},**{str(p)+'_cells_minus_spatial':ci_pair(actual_rows[f'{p}_spatial'],actual_rows[f'{p}_spatial_cells']) for p in (4,6)},**{str(p)+'_cells_minus_reference_spatial':ci_pair(subset_rows['spatial'],actual_rows[f'{p}_spatial_cells']) for p in (4,6)}}}
  print(canon(result))
if __name__=='__main__':main()
