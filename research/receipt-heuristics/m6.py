"""ReceiptQA research-only actual image transfer; no dataset training or financial authority."""
from pathlib import Path
from io import BytesIO
import csv,collections as C,hashlib,json,math,re,statistics,subprocess,sys,time,unicodedata,zipfile,os
import numpy as np
from PIL import Image,ImageOps
from scipy.stats import beta
import benchmark as b
from receipt import amount,candidates,features,geometry,baseline,norm
from m5 import money,money_text,extended_candidates,CUE,EXCLUDE_TOTAL,merge_scores,score_extra
from m3 import repairs
F=('total_price','subtotal_price','tax_price')
PIN='90a07f0f99a266585c601cf5bf938dbc8bc61dc2'
SHA={'test_label.zip':'01783b1ab41381504079a9e92e9932820e09c8b63015f7636b6b3b4ec3cb3f13','test_images.zip':'b4b94fc28950a4a890744bd70d2a91bc6af1a0c4f2db815ec615f90996cfc20b'}
TESS_SHA={'ara.traineddata':'e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729','eng.traineddata':'7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2'}
Q={'total_price':'what is the total amount for this receipt?',
   'subtotal_price':'what is the subtotal for this receipt?',
   'tax_price':'what is the total tax for this receipt?'}
CARD='what is the total card amount paid in this receipt?'
MERCHANT="what is the merchant's name on this receipt?"
SEED='receiptqa-real-transfer-m6-fixed-2027-01-01'
VARIANTS={
 'eng_hand':('eng_raw',),'eng_raw':('eng_raw',),'eng_normalized':('eng_norm',),
 'eng_crop':('eng_norm','eng_crop'),'bilingual_numeric':('bi_norm',),
 'bilingual_semantic':('bi_sem',),'bilingual_sparse':('bi_sem','bi_sparse'),
 'bilingual_crop':('bi_sem','bi_crop')}
AR_TOTAL=re.compile(r'(?:ال)?(?:اجمالي|إجمالي|إجمالى|اجمالى|المجموع|مجموع|صافي|صافى|الاجمالي|الإجمالي|الاجمالى|الإجمالى)')
AR_SUB=re.compile(r'(?:فرعي|فرعى|قبل|الفرعي|الفرعى)')
AR_TAX=re.compile(r'(?:ال)?(?:ضريبة|ضريبه|ضرائب|القيمة\s+المضافة|قيمه\s+مضافه)')
AR_DISCOUNT=re.compile(r'(?:خصم|الخصم|تخفيض)')
EGP=r'(?:egp|l\s*\.\s*e\s*\.?|le|e£|ج\s*\.\s*م\s*\.?|جنيه(?:\s+مصري)?|جنيهات)'
def H(s):return hashlib.sha256(str(s).encode()).hexdigest()
def canon(s):return json.dumps(s,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(s):return H(canon(s))
def sha_file(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def digits(t):
 t=unicodedata.normalize('NFKC',t)
 return ''.join(str(unicodedata.decimal(c)) if c.isdecimal() else {'٫':'.','٬':','}.get(c,c) for c in t)
def qmoney(s):
 if type(s)!=str:return None
 t=norm(digits(s)).strip()
 # Remove only explicit currency affixes / printed decoration; never infer currency.
 t=re.sub(r'^'+EGP+r'\s*','',t,flags=re.I);t=re.sub(r'\s*'+EGP+r'$','',t,flags=re.I).strip()
 t=re.sub(r'^\*\s*','',t)
 # Explicit Arabic decimal mark with non-cent fraction is out of this contract.
 if '٫' in s and not re.fullmatch(r'\d{2}',re.split(r'٫',s)[-1].strip()):return None
 return money(t)
def merchant_key(s):
 if type(s)!=str or norm(s) in ('not available','n/a','unknown','none',''):return ''
 return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def read_labels(folder):
 zp=folder/'test_label.zip';assert sha_file(zp)==SHA[zp.name]
 out=[];qa=C.Counter();labelstats=C.Counter()
 with zipfile.ZipFile(zp) as z:
  for f in z.infolist():
   if not f.filename.endswith('.json'):continue
   assert not ('..' in f.filename.split('/') or f.filename.startswith('/')) and f.file_size<1_000_000
   key=Path(f.filename).stem;records=json.loads(z.read(f))
   h=C.defaultdict(list)
   for row in records:
    qa[row['source']]+=1
    if row['source']=='Human':h[norm(row['question'])].append(row['answer'])
   target={}
   for field,question in Q.items():
    vv=h[question]
    value=qmoney(vv[0]) if len(vv)==1 else None
    target[field]=value;labelstats[field+':parsed']+=value is not None
    labelstats[field+':explicit_na']+=len(vv)==1 and type(vv[0])==str and norm(vv[0])=='not available'
    labelstats[field+':other_unparsed']+=value is None and not(len(vv)==1 and type(vv[0])==str and norm(vv[0])=='not available')
   labelstats['card_answer_equals_total']+=h[CARD]==h[Q['total_price']]
   m=merchant_key(h[MERCHANT][0]) if len(h[MERCHANT])==1 else ''
   out.append(dict(id=key,family=H(m) if m else None,target=target))
 assert len(out)==521 and len({r['id'] for r in out})==521
 return out,dict(qa=qa,labels=labelstats)
def seal_selection(folder,private):
 rows,audit=read_labels(folder);by=C.defaultdict(list)
 for r in rows:
  if r['family'] and r['target']['total_price'] is not None:by[r['family']].append(r)
 groups=sorted(by,key=lambda f:H(SEED+'family'+f));chosen=[]
 for f in groups[:48]:
  chosen.append(min(by[f],key=lambda r:H(SEED+r['id'])))
 assert len(chosen)>=24
 # Independent from source labels after selection: reference slice first 12 stable selected families.
 ref=[r['id'] for r in chosen[:12]]
 seal=dict(source_pin=PIN,source_sha=SHA,tessdata_sha=TESS_SHA,seed=SEED,
  label_audit=audit,eligible_known_merchant_groups=len(groups),sample_rows=len(chosen),sample_families=len(chosen),
  sample_selection=digest([r['id'] for r in chosen]),label_hash=digest([r['target'] for r in chosen]),
  reference_selection=digest(ref),reference_n=len(ref))
 (private/'seal.json').write_text(canon(seal)+'\n')
 return chosen,seal

def image_map(folder):
 file=folder/'test_images.zip';assert sha_file(file)==SHA[file.name]
 z=zipfile.ZipFile(file)
 entries={}
 for f in z.infolist():
  if f.is_dir():continue
  assert not f.filename.startswith('/') and '..' not in f.filename.split('/') and f.file_size<30_000_000
  key=Path(f.filename).stem
  if Path(f.filename).suffix.lower() in ('.jpg','.jpeg','.png','.webp'):
   if key in entries:raise ValueError('duplicate image id')
   entries[key]=f
 return z,entries
def base_image(src):
 im=ImageOps.exif_transpose(src).convert('RGB');r=min(1.,2400/max(im.size))
 return im.resize((max(1,round(im.width*r)),max(1,round(im.height*r))),Image.Resampling.LANCZOS) if r<1 else im
def prepare_seal(folder,private):
 chosen,seal=seal_selection(folder,private)
 z,entries=image_map(folder)
 assert all(r['id'] in entries for r in chosen)
 z.close()
 print(json.dumps(dict(seal=seal,reference_note="Visual reference not materialized; require independently privacy-cleared matched inputs."),sort_keys=True,indent=2))
def ocr(im,psm,lang,tess):
 buffer=BytesIO();im.save(buffer,format='PNG');start=time.perf_counter()
 try:
  result=subprocess.run(['tesseract','stdin','stdout','--tessdata-dir',str(tess),'-l',lang,'--psm',str(psm),'-c','tessedit_create_tsv=1'],
    input=buffer.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=25,check=True,env=dict(os.environ,OMP_THREAD_LIMIT='1'))
 except (subprocess.SubprocessError,ValueError):return [],True,time.perf_counter()-start
 try:words=parse_tsv(result.stdout)
 except (ValueError,TypeError,KeyError):return [],True,time.perf_counter()-start
 return words,False,time.perf_counter()-start

def parse_tsv(raw):
 reader=csv.DictReader(raw.decode('utf8',errors='replace').splitlines(),delimiter='\t')
 if not reader.fieldnames or not {'level','text','left','top','width','height'}<=set(reader.fieldnames):
  raise ValueError('OCR did not return TSV')
 words=[]
 for r in reader:
  if r.get('level')!='5' or not r.get('text','').strip():continue
  x,y,w,h=(int(r[k]) for k in ('left','top','width','height'))
  if w>0 and h>0:words.append(dict(text=r['text'],x1=x,y1=y,x2=x+w,y2=y+h))
 return words
def normalized(words):
 out=[]
 for w in words:
  text=digits(w['text']);n=qmoney(text)
  out.append(dict(w,text=money_text(n) if n is not None else text))
 return out
def semantic_cue(tokens):
 txt=' '.join(tokens);has_ar_tax=bool(AR_TAX.search(txt));has_ar_total=bool(AR_TOTAL.search(txt));has_ar_sub=bool(AR_SUB.search(txt))
 if AR_DISCOUNT.search(txt):return None
 if has_ar_sub and (has_ar_total or has_ar_tax):return 'subtotal_price'
 if has_ar_tax:return 'tax_price'
 if has_ar_total:return 'total_price'
 return None
def map_context(c,enabled):
 if not enabled:return c
 c=dict(c)
 for k in ('ctx','before','after'):
  tokens=list(c[k]);cue=semantic_cue(tokens)
  if cue:tokens.append({'total_price':'total','subtotal_price':'subtotal','tax_price':'tax'}[cue])
  c[k]=tokens
 return c
def scores(words,size,models,normalize=False,semantic=False):
 w=normalized(words) if normalize else words
 cs=candidates(w,size);out={f:{} for f in F}
 base=[(x,cs) for x in cs]
 if normalize:
  base += [(x,ctx) for x,ctx,parts in extended_candidates(w,size)]
  base += [(x['candidate'],x['context']) for x in repairs(w,size)]
 if base:
  X=[features(map_context(x,semantic),ctx,True) for x,ctx in base]
  for f,(vec,clf,*_) in models.items():
   for (x,ctx),v in zip(base,clf.predict_proba(vec.transform(X))[:,1]):
    n=str(x['value']);out[f][n]=max(out[f].get(n,0.),float(v))
 return out,{f:baseline(cs,f) for f in F}
def crop_boxes(words,size,ar=False):
 out=[];opts=[];w,h=size
 for row in geometry(words):
  txt=' '.join(x[0] for x in row);f=None
  if CUE['subtotal_price'].search(txt):f='subtotal_price'
  elif CUE['total_price'].search(txt) and not EXCLUDE_TOTAL.search(txt):f='total_price'
  elif CUE['tax_price'].search(txt):f='tax_price'
  elif ar:f=semantic_cue([x[0] for x in row])
  if f is None:continue
  lo=min(x[2] for x in row);hi=max(x[4] for x in row);ht=max(1,hi-lo)
  if ht>h*.1:continue
  b=(0,max(0,int(lo-.5*ht)),w,min(h,int(hi+.5*ht)+1))
  if b[3]>b[1]:opts.append((f,b))
 for f in F:
  for k,b in reversed(opts):
   if k==f and all(min(b[3],p[3])<=max(b[1],p[1]) for p in out):
    out.append(b);break
  if len(out)>=2:break
 return out
def crop_view(im,words,models,lang,tess,ar):
 start=time.perf_counter();heads=[];calls=0;fails=0
 for box in crop_boxes(words,im.size,ar):
  old=im.crop(box);r=min(2.,1600/old.width);z=ImageOps.autocontrast(ImageOps.grayscale(old),cutoff=1).resize((max(1,round(old.width*r)),max(1,round(old.height*r))),Image.Resampling.LANCZOS)
  q,bad,t=ocr(z,7,lang,tess);calls+=1;fails+=bad
  for x in q:
   x['x1']/=r;x['x2']/=r;x['y1']=x['y1']/r+box[1];x['y2']=x['y2']/r+box[1]
  heads.append(scores(q,im.size,models,True,ar)[0])
 return dict(fields=merge(*heads),hand={f:None for f in F},seconds=time.perf_counter()-start,calls=calls,failed=fails)
def merge(*heads):
 out={f:{} for f in F}
 for h in heads:
  for f in F:
   for n,p in h[f].items():out[f][n]=max(out[f].get(n,0.),p)
 return out
def observe(im,models,tess):
 views={}
 for prefix,lang in [('eng','eng'),('bi','ara+eng')]:
  start=time.perf_counter();w,bad,t=ocr(im,6,lang,tess)
  raw,hand=scores(w,im.size,models,False,False)
  x,_=scores(w,im.size,models,True,False)
  if prefix=='bi':sem,_=scores(w,im.size,models,True,True)
  elapsed=time.perf_counter()-start
  views[prefix+'_raw']=dict(fields=raw,hand=hand,seconds=elapsed,calls=1,failed=int(bad))
  views[prefix+'_norm']=dict(fields=x,hand=hand,seconds=elapsed,calls=1,failed=int(bad))
  if prefix=='bi':views['bi_sem']=dict(fields=sem,hand=hand,seconds=elapsed,calls=1,failed=int(bad))
  views[prefix+'_crop']=crop_view(im,w,models,lang,tess,prefix=='bi')
 start=time.perf_counter();w,bad,t=ocr(im,11,'ara+eng',tess);d,hand=scores(w,im.size,models,True,True)
 views['bi_sparse']=dict(fields=d,hand=hand,seconds=time.perf_counter()-start,calls=1,failed=int(bad))
 return views
def predict(row,variant):
 names=VARIANTS[variant];out={}
 for f in F:
  allv=C.defaultdict(list)
  for v in names:
   for n,p in row['views'][v]['fields'][f].items():allv[n].append(p)
  # .05 fixed view agreement bonus, as M5 crop; no tuning on ReceiptQA.
  scores={n:min(1.,max(p)+.05*(len(p)-1)) for n,p in allv.items()}
  ranked=sorted(scores,key=lambda n:(-scores[n],int(n)))
  out[f]={'best':(int(ranked[0]),scores[ranked[0]]) if ranked else (None,0.),'reach':list(scores)}
  if variant=='eng_hand':out[f]['best']=(row['views'][names[0]]['hand'][f],1.)
 return out,names
def metrics(rows,variant,cut):
 fs={f:C.Counter() for f in F};rc=C.Counter();tt=[]
 for r in rows:
  x,names=predict(r,variant);exact=True;knownexact=True
  for f in F:
   c=fs[f];g=r['target'][f];p,conf=x[f]['best'];p=p if conf>=cut else None
   c['present']+=g is not None;c['reach']+=g is not None and str(g) in x[f]['reach'];c['accepted']+=p is not None;c['correct']+=p is not None and p==g
   c['wrong_present']+=p is not None and g is not None and p!=g;c['unlabeled_output']+=p is not None and g is None;c['missing_present']+=g is not None and p is None
   exact&=p==g;knownexact&=g is None or g==p
  rc['record_exact']+=exact;rc['known_record_exact']+=knownexact;rc['calls']+=sum(r['views'][n]['calls'] for n in names);rc['failed']+=sum(r['views'][n]['failed'] for n in names)
  tt.append(sum(r['views'][n]['seconds'] for n in names))
 f={k:dict(c,f1=2*c['correct']/max(1,c['present']+c['accepted']),precision=c['correct']/max(1,c['accepted']),
   recall=c['correct']/max(1,c['present']),upper95=float(beta.ppf(.95,c['accepted']-c['correct']+1,c['correct'])) if c['correct'] else 1.) for k,c in fs.items()}
 return dict(rc,fields=f,n=len(rows),mean_seconds=statistics.mean(tt),p95_seconds=float(np.quantile(tt,.95)),macro_f1=float(np.mean([m['f1'] for m in f.values()])))
def reference_metrics(rows,path):
 # Blinded agent-assisted visual annotations only; separate from runtime, no model identity/time.
 if not path.exists():return None
 preds=json.loads(path.read_text());assert len(preds)==12 and all(set(x)==set(F) and all(type(v) is int or v is None for v in x.values()) for x in preds)
 out={}
 for f in F:
  c=C.Counter()
  for r,p in zip(rows[:12],preds):
   g=r['target'][f];v=p[f];c['present']+=g is not None;c['accepted']+=v is not None;c['correct']+=v is not None and v==g
   c['wrong_present']+=v is not None and g is not None and v!=g;c['unlabeled_output']+=v is not None and g is None
  out[f]=dict(c,f1=2*c['correct']/max(1,c['present']+c['accepted']))
 return out
def report(cache,private):
 rows=cache['rows'];return dict(seal=cache['seal'],policy='fixed .65 main; .85,.95 risk/coverage; no ReceiptQA tuning',
  variants={name:{str(c):metrics(rows,name,c) for c in (.65,.85,.95)} for name in VARIANTS},
  reference_slice={name:metrics(rows[:12],name,.65) for name in VARIANTS},
  agent_assisted_reference=reference_metrics(rows,private/'blinded-predictions.json'))
def main(data,cord,private,mode):
 private.mkdir(parents=True,exist_ok=True)
 if mode=='prepare':prepare_seal(data,private);return
 if mode=='replay':cache=json.loads((private/'private-cache.json').read_text())
 elif mode=='collect':
  chosen,seal=seal_selection(data,private);z,entries=image_map(data)
  label_rows,_=read_labels(data);label_ids={r['id'] for r in label_rows}
  assert label_ids<=set(entries) and all(r['id'] in entries for r in chosen)
  seal['image_inventory']={'label_files':len(label_ids),'image_files':len(entries),'paired':len(label_ids&set(entries)),'unlabeled_images_excluded':len(set(entries)-label_ids)}
  (private/'seal.json').write_text(canon(seal)+'\n')
  tess=data/'tessdata'
  for name,expected in TESS_SHA.items():assert sha_file(tess/name)==expected
  rs,_=b.data(cord);models={f:b.fit(rs['train'],True,f) for f in F}
  out=[]
  for i,r in enumerate(chosen):
   with Image.open(BytesIO(z.read(entries[r['id']]))) as source:
    im=base_image(source);v=observe(im,models,tess)
   out.append({'key':H(r['id']),'family':r['family'],'target':r['target'],'views':v})
   if (i+1)%6==0:print('observed',i+1,'/',len(chosen),file=sys.stderr,flush=True)
  z.close();cache=dict(seal=seal,rows=out);(private/'private-cache.json').write_text(canon(cache)+'\n')
 else:raise ValueError(mode)
 print(json.dumps(report(cache,private),indent=2,sort_keys=True))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),sys.argv[4])
