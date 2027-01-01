"""Independent KORIE numeric-region OCR diagnostic, local aggregate only (not whole-receipt KIE)."""
import collections as C,json,re,statistics,sys,time,zipfile
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
import m6,m9
SEED='receipt-m10-korie-regions-v1'
SOURCE_SHA='71d2f56214d090f9adcbd3eed7142a450abcee786e49bdf70d13dac72c9d9a54'
ITEMS_SHA='8a4bb592f698a39eb4c6cee534fee27e4b6e4a1d7f78a393cc089e15dc4d7780'
KINDS=('Item_Quantity_Item_Weight','Item_Unit_Price','Item_Total_Price')
def numeric(s):
 # Strict printed numeric transcription only. No decimal inference, no unit conversion.
 if not isinstance(s,str):return None
 s=s.strip()
 if not re.fullmatch(r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',s,flags=re.ASCII):return None
 if len(re.sub(r'\D','',s))>9:return None
 return s.replace(',','')
def output(words):
 # Read only a single OCR row; don't merge multiple printed numeric fields or guess digits.
 from receipt import geometry
 rr=geometry(words)
 if len(rr)!=1:return None
 s=''.join(t[0] for t in rr[0]) if len(rr[0])>1 and all(re.fullmatch(r'[\d.,]+',t[0],flags=re.ASCII) for t in rr[0]) and all(0<=b[1]-a[3]<=max(2,.22*min(a[4]-a[2],b[4]-b[2])) for a,b in zip(rr[0],rr[0][1:])) else ' '.join(t[0] for t in rr[0])
 return numeric(s)
def select(z):
 imgs={Path(x).with_suffix('').as_posix() for x in z.namelist() if x.endswith('.jpg')}
 txt={Path(x).with_suffix('').as_posix() for x in z.namelist() if x.endswith('.txt')}
 assert len(imgs)==len(txt)==1786 and imgs==txt
 assert all(not x.startswith('/') and '..' not in Path(x).parts for x in z.namelist())
 by=C.defaultdict(list);audit=C.Counter()
 for stem in sorted(txt):
  name=Path(stem).name
  m=re.fullmatch(r'(IMG\d+)_(Item_Quantity_Item_Weight|Item_Unit_Price|Item_Total_Price)',name)
  if not m:continue
  parent,kind=m.groups();audit[kind+':all']+=1
  label=z.read(stem+'.txt').decode('utf-8-sig').strip();v=numeric(label)
  if v is None:audit[kind+':excluded']+=1;continue
  by[kind].append((parent,stem,v))
 chosen=[];used=set()
 # 20 distinct parent groups per field, fixed pre-OCR; no use of contact/address or other crops.
 for kind in KINDS:
  rows=sorted(by[kind],key=lambda r:m6.H(SEED+r[0]))
  part=[r for r in rows if r[0] not in used][:20]
  assert len(part)==20
  chosen+=[(kind,*r) for r in part];used.update(r[0] for r in part)
 assert len(used)==len(chosen)==60
 seal=dict(seed=SEED,source_sha=SOURCE_SHA,items_csv_sha=ITEMS_SHA,n=len(chosen),parent_groups=len(used),eligible_parent_groups=len({r[0] for rr in by.values() for r in rr}),
    fields={k:len(by[k]) for k in KINDS},audit=dict(audit),selection=m6.digest([(k,p,s) for k,p,s,v in chosen]),labels=m6.digest([v for k,p,s,v in chosen]))
 return chosen,seal
def run(folder,private,tess):
 assert m6.sha_file(folder/'ocr-test.zip')==SOURCE_SHA and m6.sha_file(folder/'items_test.csv')==ITEMS_SHA
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 with zipfile.ZipFile(folder/'ocr-test.zip') as z:
  rows,seal=select(z);p=private/'korie-seal.json'
  if p.exists():assert json.loads(p.read_text())==seal
  else:p.write_text(m6.canon(seal)+'\n')
  cache=private/'korie-crop-cache.json'
  if cache.exists():
   records=json.loads(cache.read_text());assert [(x['key'],x['gold']) for x in records]==[(m6.H(stem),v) for k,p,stem,v in rows]
  else:
   records=[]
   for k,p,stem,gold in rows:
    with Image.open(BytesIO(z.read(stem+'.jpg'))) as im:
     raw=m6.base_image(im);start=time.perf_counter();w,f,_=m6.ocr(raw,7,'eng',tess);sec=time.perf_counter()-start
     start=time.perf_counter();g=ImageOps.autocontrast(raw.convert('L'),cutoff=1);scale=min(3.,max(1.,60/g.height),2400/g.width)
     g=g.resize((max(1,round(g.width*scale)),max(1,round(g.height*scale))),Image.Resampling.LANCZOS);pad=max(4,round(g.height*.1));g=ImageOps.expand(g,border=pad,fill=255)
     t,ff,_=m6.ocr(g,7,'eng',tess);secs=time.perf_counter()-start
    records.append(dict(key=m6.H(stem),kind=k,gold=gold,raw=output(w),scaled=output(t),seconds=[sec,secs],failed=[f,ff]))
   cache.write_text(m6.canon(records)+'\n')
 res={}
 for k in (*KINDS,'all'):
  rr=[r for r in records if k=='all' or r['kind']==k];res[k]=dict(n=len(rr),
    raw_exact=sum(r['raw']==r['gold'] for r in rr),scaled_exact=sum(r['scaled']==r['gold'] for r in rr),
    either_exact=sum(r['raw']==r['gold'] or r['scaled']==r['gold'] for r in rr),
    rescues=sum(r['raw']!=r['gold'] and r['scaled']==r['gold'] for r in rr),
    regressions=sum(r['raw']==r['gold'] and r['scaled']!=r['gold'] for r in rr),
    raw_missing=sum(r['raw'] is None for r in rr),scaled_missing=sum(r['scaled'] is None for r in rr))
 return dict(seal=seal,metrics=res,mean_seconds=[statistics.mean(r['seconds'][i] for r in records) for i in (0,1)],failed=[sum(r['failed'][i] for r in records) for i in (0,1)])
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
