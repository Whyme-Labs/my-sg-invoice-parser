"""KORIE full-image local-only benchmark; explicit compound-name label diagnostic."""
import csv,zipfile,collections as C,sys,json,re,math,statistics,unicodedata
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image,ImageOps
import m8,m6,m7,m9,korie_crop,korie_full_audit
from functools import lru_cache
# Pure string parsers are repeatedly called by the prior role model; bounded local memoization preserves values.
m6.qmoney=lru_cache(maxsize=32768)(m6.qmoney)
m8.qty=lru_cache(maxsize=32768)(m8.qty)
from receipt import geometry,norm
SEED='receipt-m12-korie-whole-v1'
SHA=korie_full_audit.SHA
TESS={'eng.traineddata':'7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2','kor.traineddata':'6b85e11d9bbf07863b97b3523b1b112844c43e713df8b66418a081fd1060b3b2'}
CONTACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\d)\d{6}[- ]\d{7}(?!\d)|(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)|(?<!\d)01[016789][- ]\d{3,4}[- ]\d{4}(?!\d)')
SUMMARY=re.compile(r'합계|소계|총액|총합|결제|부가세|세액|과세|면세|거스름|받은금액|카드|현금|할인|영수증|승인|거래번호|사업자|전화|감사|수량\s*단가|금액\s*합계')
HANGUL=re.compile('[가-힣]')
def val(s,f):
 if not isinstance(s,str):return None
 s=unicodedata.normalize('NFKC',s).strip()
 if f=='name':return m8.name(s)
 if not re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?',s,flags=re.ASCII):return None
 from decimal import Decimal
 v=Decimal(s.replace(',',''))*100
 if v!=v.to_integral_value() or v<0 or v>100000000000:return None
 if f=='qty' and not 0<v<=100000:return None
 return int(v)
def derived_name(s):
 # Source Item_Name often contains a complete row string incl all numeric fields.
 # Diagnostic only: take first comma-delimited Hangul-bearing segment when suffix has only numeric/punctuation.
 if not isinstance(s,str) or ',' not in s:return None
 a,tail=s.split(',',1)
 if not HANGUL.search(a) or not re.fullmatch(r'[\d\s,.$*#()\-+]+',tail,flags=re.ASCII) or not re.search(r'\d',tail):return None
 return m8.name(a)
def compact(s):return ''.join(c for c in s if c.isalnum()) if s else None
def hangul_only(s):return ''.join(HANGUL.findall(s)) or None if s else None
def dhash(im):
 im=ImageOps.exif_transpose(im).convert('L').resize((17,16),Image.Resampling.LANCZOS)
 v=np.asarray(im);return int(''.join('1' if q else '0' for q in (v[:,1:]>=v[:,:-1]).flatten()),2)
def freeze(folder,m10,private):
 full=folder/'detection-test.zip';assert m6.sha_file(full)==SHA
 assert m6.sha_file(folder/'items_test.csv')==korie_crop.ITEMS_SHA and m6.sha_file(folder/'ocr-test.zip')==korie_crop.SOURCE_SHA
 with zipfile.ZipFile(folder/'ocr-test.zip') as z:
  old,seal=korie_crop.select(z);assert seal==json.loads((m10/'korie-seal.json').read_text());exposed={r[1] for r in old}
 rows=C.defaultdict(list);audit=C.Counter()
 with open(folder/'items_test.csv',encoding='utf-8-sig') as f:
  for r in csv.DictReader(f):rows[r['image_name']].append(r)
 out=[]
 with zipfile.ZipFile(full) as z:
  images={Path(x.filename).stem:x.filename for x in z.infolist() if Path(x.filename).suffix.lower() in ('.jpg','.jpeg','.png')}
  assert len(images)==156
  for key in sorted(set(images)&set(rows)-exposed):
   rr=rows[key]
   if any(CONTACT.search(x['Item_Name']) for x in rr):audit['label_contact_quarantine']+=1;continue
   raw=[];d=[]
   for x in rr:
    g=dict(name=val(x['Item_Name'],'name'),qty=val(x['Number of units'],'qty'),unit=val(x['Price'],'unit'),price=val(x['Total Price'],'price'))
    ng=dict(g,name=derived_name(x['Item_Name']))
    for k,f in [('Item_Name','name'),('Number of units','qty'),('Price','unit'),('Total Price','price')]:
     audit[f+':parsed']+=g[f] is not None;audit[f+':unparseable_nonempty']+=bool(x[k]) and g[f] is None
    audit['compound_segment_available']+=ng['name'] is not None;raw.append(g);d.append(ng)
   with Image.open(BytesIO(z.read(images[key]))) as im:
    im.verify()
   with Image.open(BytesIO(z.read(images[key]))) as im:
    ph=dhash(im);aspect=im.width/im.height
   # Exact normalized name roster (multi-item only) or near image dHash, not a guarantee of independent merchant.
   sig=tuple(sorted(x['name'] for x in raw if x['name'] is not None))
   out.append(dict(key=key,path=images[key],gold=raw,derived=d,ph=ph,aspect=aspect,sig=sig))
 parent=list(range(len(out)))
 def find(i):
  while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,r in enumerate(out):
  for j in range(i):
   q=out[j]
   if (len(r['sig'])>=2 and r['sig']==q['sig']) or (abs(math.log(r['aspect']/q['aspect']))<.05 and (r['ph']^q['ph']).bit_count()<=12):parent[find(i)]=find(j)
 by=C.defaultdict(list)
 for i,r in enumerate(out):by[find(i)].append(r)
 reps=[min(v,key=lambda r:m6.H(SEED+r['key'])) for v in by.values()]
 reps.sort(key=lambda r:m6.H(SEED+'family'+r['key']));chosen=reps[:36]
 seal=dict(source_sha=SHA,item_csv_sha=korie_crop.ITEMS_SHA,prior_crop_parents=60,eligible_parents=len(out),components=len(reps),quarantined_duplicate=len(out)-len(reps),selected=len(chosen),remaining_components=len(reps)-len(chosen),audit=dict(audit),selection=m6.digest([r['key'] for r in chosen]),labels=m6.digest([r['gold'] for r in chosen]),derived_labels=m6.digest([r['derived'] for r in chosen]))
 p=private/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 return chosen,seal
def acquire(folder,rows,tess,private):
 p=private/'observations.json'
 if p.exists():
  out=json.loads(p.read_text());assert [r['key'] for r in out]==[m6.H(r['key']) for r in rows] and [r['gold'] for r in out]==[r['gold'] for r in rows];return out
 out=[]
 with zipfile.ZipFile(folder/'detection-test.zip') as z:
  for r in rows:
   with Image.open(BytesIO(z.read(r['path']))) as im:
    base=m6.base_image(im);views={}
    for lang in ('eng','kor+eng'):
     vv={}
     # Matched input pixels and PSM; model language only changes.
     for v,psm in [('block',6),('sparse',11)]:
      words,bad,sec=m6.ocr(base,psm,lang,tess);vv[v]=dict(words=words,size=base.size,failed=bad,seconds=sec)
     views[lang]=vv
   hits=sum(bool(CONTACT.search(' '.join(t['text'] for t in v['words']))) for vv in views.values() for v in vv.values())
   # Conservative OCR screening, not comprehensive privacy review; exclude entire document from scoring.
   out.append(dict(key=m6.H(r['key']),gold=r['gold'],derived=r['derived'],views=views,quarantine=bool(hits)))
   if len(out)%4==0:print('observed',len(out),'/',len(rows),file=sys.stderr,flush=True)
 p.write_text(m6.canon(out)+'\n');return out
def korean_hand(view):
 rows=geometry(view['words']);result=[]
 for row in rows:
  text=' '.join(t[0] for t in row)
  if SUMMARY.search(text) or m8.SUMMARY.search(text):continue
  nums=[(i,val(t[0],'price')) for i,t in enumerate(row) if val(t[0],'price') is not None]
  # Require literal Hangul-bearing text before numeric columns. Full printed words, no inferred name.
  hang=[i for i,t in enumerate(row) if HANGUL.search(t[0])]
  if not nums or not hang:continue
  after=[(i,x) for i,x in nums if i>max(hang)]
  if not after:continue
  first,last=min(hang),max(hang)
  nm=m8.name(' '.join(t[0] for t in row[first:last+1]))
  if not nm:continue
  qty=val(row[after[0][0]][0],'qty') if len(after)>=3 else None
  unit=after[-2][1] if len(after)>=3 else None;price=after[-1][1]
  # Preserve literal amounts only; do not infer quantity=1 or derive price.
  result.append(dict(value=dict(name=nm,qty=qty,unit=unit,price=price),confidence={}))
 return result
def reach_fast(rows,views):
 # Identical literal candidate enumeration to M8 reach, omit unused expensive feature construction.
 counts={f:C.Counter() for f in m8.FIELDS}
 for r in rows:
  bag={f:set() for f in m8.FIELDS}
  for v in views:
   for row in geometry(r['views'][v]['words']):
    tt=[t[0] for t in row]
    for i,x in enumerate(tt):
     for f in m8.FIELDS[1:]:
      z=m8.val(x,f)
      if z is not None:bag[f].add(z)
     for j in range(i+1,min(len(tt),i+12)+1):
      for seq in (tt[i:j],tt[i:j][::-1]):
       z=m8.name(' '.join(seq))
       if z is not None:bag['name'].add(z)
  for f,k in counts.items():
   labels=[x[f] for x in r['gold'] if x[f] is not None]
   k['gold']+=len(labels);k['reachable']+=sum(z in bag[f] for z in labels)
 return {f:dict(v) for f,v in counts.items()}
def evaluate(rows,role,cuts):
 result={};preds={}
 for lang in ('eng','kor+eng'):
  for mode in ('block','sparse'):
   pp=[];hh=[]
   for r in rows:
    tmp=dict(views=r['views'][lang]);obs,probs=m8.probs(tmp,mode,{'linear':role});pp.append(m8.reconstruct(obs,probs.get('linear',[]),'linear',cuts,True));hh.append(korean_hand(tmp['views'][mode]))
   preds[lang+':'+mode+':m8']=pp;preds[lang+':'+mode+':hand']=hh
 for k,pp in preds.items():
  derived=[dict(gold=r['derived']) for r in rows]
  compact_rows=[dict(gold=[dict(g,name=compact(g['name'])) for g in r['derived']]) for r in rows]
  compact_preds=[[dict(x,value=dict(x['value'],name=compact(x['value']['name']))) for x in p] for p in pp]
  hangul_rows=[dict(gold=[dict(g,name=hangul_only(g['name'])) for g in r['derived']]) for r in rows]
  hangul_preds=[[dict(x,value=dict(x['value'],name=hangul_only(x['value']['name']))) for x in p] for p in pp]
  result[k]=dict(raw=m8.metrics(rows,pp),numeric_fields=m8.metrics(rows,pp,('qty','unit','price')),derived_segment=m8.metrics(derived,pp),compact_segment=m8.metrics(compact_rows,compact_preds),hangul_only_segment=m8.metrics(hangul_rows,hangul_preds))
 reach={}
 for lang in ('eng','kor+eng'):
  rr=[dict(gold=r['gold'],views=r['views'][lang]) for r in rows];dd=[dict(gold=r['derived'],views=r['views'][lang]) for r in rows]
  reach[lang]=dict(raw=reach_fast(rr,('block','sparse')),derived=reach_fast(dd,('block','sparse')))
 # paired family bootstrap raw macro F1 delta for unchanged prior role model, sparse language only comparison
 def counts(r,p):
  out=[]
  for f in m8.FIELDS:
   g=C.Counter(x[f] for x in r['gold'] if x[f] is not None);z=C.Counter(x['value'][f] for x in p if x['value'][f] is not None)
   out.append([sum(g.values()),sum(z.values()),sum((g&z).values())])
  return out
 a=np.asarray([counts(r,p) for r,p in zip(rows,preds['eng:sparse:m8'])]);b=np.asarray([counts(r,p) for r,p in zip(rows,preds['kor+eng:sparse:m8'])])
 ix=np.random.default_rng(12).integers(0,len(rows),(1000,len(rows)))
 def mf(x):
  s=x[ix].sum(axis=1);return np.mean(2*s[:,:,2]/np.maximum(1,s[:,:,0]+s[:,:,1]),axis=1)
 boot=[float(v) for v in np.quantile(mf(b)-mf(a),[.025,.975])]
 return dict(variants=result,reach=reach,sparse_role_language_delta95=boot)
def geometry_diagnostic(folder,selected,observed):
 # Annotated geometry only; unknown class codes never used to assign semantic roles.
 out=C.defaultdict(C.Counter)
 with zipfile.ZipFile(folder/'detection-test.zip') as z:
  labels={Path(x.filename).stem:x.filename for x in z.infolist() if x.filename.endswith('.txt')}
  for a,r in zip(selected,observed):
   if r['quarantine']:continue
   with Image.open(BytesIO(z.read(a['path']))) as im:
    if im.getexif().get(274,1)!=1:out['screen']['orientation_skipped']+=1;continue
   rect=[]
   for l in z.read(labels[a['key']]).decode('utf-8-sig').splitlines():
    if not l.strip():continue
    _,cx,cy,w,h=l.split();cx,cy,w,h=map(float,(cx,cy,w,h));rect.append((cx-w/2,cy-h/2,cx+w/2,cy+h/2))
   for lang,vv in r['views'].items():
    for mode,v in vv.items():
     w,h=v['size'];centers=[((x['x1']+x['x2'])/2/w,(x['y1']+x['y2'])/2/h) for x in v['words']]
     q=out[lang+':'+mode];q['rectangles']+=len(rect);q['with_any_word_center']+=sum(any(x0<=x<=x1 and y0<=y<=y1 for x,y in centers) for x0,y0,x1,y1 in rect)
 return {k:dict(v) for k,v in out.items()}
def run(folder,m10,m8p,tess,private):
 for f,sha in TESS.items():assert m6.sha_file(tess/f)==sha
 private.mkdir(exist_ok=True);selected,seal=freeze(folder,m10,private)
 allrows=acquire(folder,selected,tess,private);rows=[r for r in allrows if not r['quarantine']]
 assert rows, 'All receipts excluded by conservative privacy screening.'
 tr=json.loads((m8p/'train.json').read_text());assert m6.digest([r['key'] for r in tr])==json.loads((m8p/'seal.json').read_text())['selection']['train']
 role=m8.fit(tr,'linear');cuts=json.loads((m8p/'policy.json').read_text())['chosen']['field_specific'][2]
 return dict(seal=seal,tessdata_sha=TESS,privacy_screen=dict(selected=len(allrows),quarantined=len(allrows)-len(rows),scored=len(rows),scored_selection=m6.digest([r['key'] for r in rows]),limitation='Local OCR pattern screen, not comprehensive image privacy or merchant review; no raw export or training.'),
  ocr_seconds={lang:statistics.mean(sum(v['seconds'] for v in r['views'][lang].values()) for r in allrows) for lang in ('eng','kor+eng')},
  failed={lang:sum(v['failed'] for r in allrows for v in r['views'][lang].values()) for lang in ('eng','kor+eng')},geometry=geometry_diagnostic(folder,selected,allrows),results=evaluate(rows,role,cuts))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
