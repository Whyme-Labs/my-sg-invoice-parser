"""Research-only ReceiptQA held merchant-label groups, header evidence acquisition.
No raw image/text/model exported; no inferred dates, merchant names or transaction IDs."""
import collections as C, hashlib, json, re, sys, statistics, zipfile, math, unicodedata, random
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
import m6,m7,m8,m11,m7_headers as old
from receipt import geometry
SEED='receipt-m14-header-acquisition-2027-01-02'
FIELDS=tuple(old.Q)
CONTACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)|(?<!\d)01[016789][- ]\d{3,4}[- ]\d{4}(?!\d)')
NOT_NAME=re.compile(r'(?i)\b(?:tax|invoice|receipt|date|time|tel|phone|address|vat|cashier|customer|branch|www|total|bill|payment)\b|(?:فاتورة|ضريبة|هاتف|تاريخ|رقم)')
STRONG_ID=re.compile(r'(?i)\b(?:receipt|invoice|bill|transaction)\s*(?:no\.?|number|#|:)\s*|(?:رقم\s*(?:الفاتورة|الإيصال)|فاتورة\s*رقم)')
DATE_CUE=re.compile(r'(?i)\bdate\b|تاريخ')
def choose(folder):
 rows,_=m6.read_labels(folder);by=C.defaultdict(list)
 for r in rows:
  if r['family'] and r['target']['total_price'] is not None:by[r['family']].append(r)
 rest=set(by);prior=[]
 for seed,tag,n in [(m6.SEED,'family',48),(m7.SEED,'transfer',24),(m8.SEED,'transfer',18),(m11.SEED,'transfer',16)]:
  p=sorted(rest,key=lambda f:m6.H(seed+tag+f))[:n];rest-=set(p);prior+=p
 assert len(prior)==106 and len(rest)==42
 chosen=[min(by[f],key=lambda r:m6.H(SEED+r['id'])) for f in sorted(rest,key=lambda f:m6.H(SEED+f))]
 target,audit=old.canonical_targets(folder)
 return chosen,target,dict(seed=SEED,prior_groups=106,n=len(chosen),selection=m6.digest([x['id'] for x in chosen]),labels=m6.digest([target[m6.H(x['id'])] for x in chosen]),source=m6.SHA,source_label_audit=dict(audit))
def row_candidates(v):
 w,h=v['size'];res={f:[] for f in FIELDS};rr=geometry(v['words'])
 for i,ts in enumerate(rr):
  if not ts:continue
  y=(min(t[2] for t in ts)+max(t[4] for t in ts))/2/h
  hh=(max(t[4] for t in ts)-min(t[2] for t in ts))/h
  x0=min(t[1] for t in ts)/w;x1=max(t[3] for t in ts)/w
  # Candidate evidence is contiguous actual OCR words; both direction orders
  # are considered only for bilingual OCR. No name dictionaries.
  for seq in (ts,ts[::-1]):
   line=old.basic(' '.join(t[0] for t in seq))
   compact=re.sub(r'\s*([./-])\s*',r'\1',line)
   for match in old.DATE.finditer(compact):
    val=old.date(match.group())
    if val:res['date'].append((val, .65+.20*(1-y)+.18*bool(DATE_CUE.search(line)),y))
   for cue in STRONG_ID.finditer(line):
    tail=line[cue.end():].strip(' #:')
    m=old.ID.match(tail)
    if m and not old.DATE.match(tail):
     val=old.rid(m.group())
     if val:res['receipt_id'].append((val,.85+.14*(1-y),y))
   if old.CUE.search(line) and not old.DATE.search(compact):
    for m in old.ID.finditer(line):
     val=old.rid(m.group())
     if val:res['receipt_id'].append((val,.40+.18*(1-y),y))
   if y<=.33 and i<12:
    for a in range(len(seq)):
     for b in range(a+1,min(len(seq),a+7)+1):
      s=' '.join(t[0] for t in seq[a:b]);v0=old.merchant(s)
      if not v0 or not any(c.isalpha() for c in s) or len(s)>100 or NOT_NAME.search(s):continue
      alpha=sum(c.isalpha() for c in s)/max(1,sum(not c.isspace() for c in s))
      if alpha<.65:continue
      # Whole-line preference; smaller spans require prominent lettering.
      score=.40+.28*(1-y)+min(.20,hh*7)+.10*(b-a==len(seq))-.06*bool(re.search(r'\d',s))
      res['merchant'].append((v0,score,y))
 return res
def aggregate(views,augment=False):
 pp={f:C.defaultdict(list) for f in FIELDS}
 for k,v in views.items():
  if not augment and k=='crop':continue
  for f,items in row_candidates(v).items():
   for val,sc,y in items:pp[f][val].append((k,sc,y))
 out={}
 for f,vals in pp.items():
  out[f]={}
  for val,obs in vals.items():
   # Same pixel source; corroboration is diagnostic, not independent.
   # Count at most one contribution per view (and only if same physical band).
   best=max(obs,key=lambda a:a[1]);agree=len({k for k,s,y in obs if abs(y-best[2])<=.04})
   out[f][val]=max(s for k,s,y in obs)+.07*(agree-1)
 return out
def predict(p,cut=None,legacy=False):
 out={}
 for f,c in p.items():
  ranks=sorted(c,key=lambda k:(c[k],k),reverse=True) if legacy else sorted(c,key=lambda k:(-c[k],k));v=ranks[0] if ranks else None
  if v and cut is not None and (c[v]<cut or len(ranks)>1 and c[v]-c[ranks[1]]<.035):v=None
  out[f]=v
 return out
def acquire(folder,private,chosen,target,seal,tess):
 cache=private/'observations.json';sp=private/'seal.json'
 if sp.exists():assert json.loads(sp.read_text())==seal
 else:sp.write_text(m6.canon(seal)+'\n')
 if cache.exists():
  ans=json.loads(cache.read_text());assert [r['key'] for r in ans]==[m6.H(x['id']) for x in chosen];assert [r['gold'] for r in ans]==[target[r['key']] for r in ans];return ans
 z,entries=m6.image_map(folder);out=[]
 with z:
  for x in chosen:
   key=m6.H(x['id'])
   with Image.open(BytesIO(z.read(entries[x['id']]))) as im:
    im=m6.base_image(im);views=m7.observe(im,tess,'ara+eng')
    # Top-third observed crop, no annotation-based region. Match geometry
    # to same parent image; no crop-only scale features.
    ch=max(1,round(im.height*.35));c=ImageOps.autocontrast(ImageOps.grayscale(im.crop((0,0,im.width,ch))),cutoff=1)
    scale=min(2.,2000/c.width);c=c.resize((max(1,round(c.width*scale)),max(1,round(c.height*scale))),Image.Resampling.LANCZOS)
    ww,bad,t=m6.ocr(c,6,'ara+eng',tess)
    for a in ww:
     for k in ('x1','x2','y1','y2'):a[k]/=scale
    views['crop']=dict(words=ww,size=im.size,failed=bad,seconds=t)
   # Conservative screen; avoid displaying any raw content. This is NOT a
   # comprehensive privacy assessment.
   quarantine=any(CONTACT.search(' '.join(w['text'] for w in v['words'])) for v in views.values())
   out.append(dict(key=key,gold=target[key],views=views,quarantine=quarantine))
   if len(out)%4==0:print('acquired',len(out),'/',len(chosen),file=sys.stderr,flush=True)
 cache.write_text(m6.canon(out)+'\n');return out
def evaluate(rows):
 result={};kept=[r for r in rows if not r['quarantine']]
 def metric(pools,cut=None,legacy=False):
  cs={f:C.Counter() for f in FIELDS};correct=wrong=accepted=0;all_exact=0
  for r,p in zip(kept,pools):
   pred=predict(p,cut,legacy);ok=True
   for f,c in cs.items():
    g=r['gold'][f];v=pred[f];c['labeled']+=g is not None
    c['reach']+=g is not None and g in p[f];c['accepted']+=v is not None
    c['correct']+=v is not None and v==g;c['wrong_present']+=g is not None and v is not None and v!=g
    c['unlabeled_output']+=g is None and v is not None
    ok &= v==g
   all_exact+=ok
  for f,c in cs.items():c['f1']=2*c['correct']/max(1,c['accepted']+c['labeled'])
  return dict(fields={f:dict(c) for f,c in cs.items()},macro_f1=statistics.mean(c['f1'] for c in cs.values()),exact_records=all_exact,n=len(kept))
 bas=[old.candidates(dict(views={k:v for k,v in r['views'].items() if k!='crop'})) for r in kept]
 plain=[aggregate(r['views']) for r in kept]
 crop=[aggregate(r['views'],True) for r in kept]
 pools={'m7_header':bas,'structural_same_ocr':plain,'structural_with_crop':crop}
 for k,p in pools.items():result[k]=metric(p,legacy=k=='m7_header')
 result['crop_selective']=metric(crop,.90)
 paired={f:C.Counter() for f in FIELDS}
 for r,a,b in zip(kept,bas,crop):
  pa,pb=predict(a,legacy=True),predict(b)
  for f,c in paired.items():
   g=r['gold'][f]
   if g is None:continue
   c['rescues']+=pa[f]!=g and pb[f]==g;c['regressions']+=pa[f]==g and pb[f]!=g
 result['paired']=dict(paired);result['selected']=len(rows);result['quarantined']=len(rows)-len(kept)
 result['ocr_failure_count']=sum(v['failed'] for r in rows for v in r['views'].values())
 # Timing is cached acquisition time, not independent wall-clock runtime.
 result['mean_ocr_seconds_by_view']={k:statistics.mean(r['views'][k]['seconds'] for r in rows) for k in rows[0]['views']}
 # Seeded receipt-level paired bootstrap, one selection per normalized merchant-label group.
 if kept:
  bpred=[predict(a,legacy=True) for a in bas];cpred=[predict(a) for a in crop]
  def score(p,idx):
   return statistics.mean(2*sum(p[i][f] is not None and p[i][f]==kept[i]['gold'][f] for i in idx)/max(1,sum(p[i][f] is not None for i in idx)+sum(kept[i]['gold'][f] is not None for i in idx)) for f in FIELDS)
  rng=random.Random(113);ds=[]
  for _ in range(2000):
   idx=[rng.randrange(len(kept)) for _ in kept]
   ds.append(score(cpred,idx)-score(bpred,idx))
  ds.sort();result['paired_bootstrap_delta_95']=[ds[50],ds[1949]]
 return result
if __name__=='__main__':
 folder,private,tess=map(Path,sys.argv[1:4])
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 chosen,target,seal=choose(folder)
 rows=acquire(folder,private,chosen,target,seal,tess)
 print(json.dumps(dict(seal=seal,metrics=evaluate(rows)),sort_keys=True,indent=2))
