"""Source-box diagnostic and new receipt anchor ranking, local research only."""
import collections as C,json,sys,re,zipfile,statistics,random,math
from pathlib import Path
from io import BytesIO
from PIL import Image
import pyarrow.parquet as pq
import sroie,m6,m7,m8,m14,m15,m16,m17,receiptbench_intake as src
from receipt import geometry
SEED='receiptbench-m18-2027-01-02'
CORP=re.compile(r'(?i)\b(?:sdn\s*\.?\s*bhd|berhad|bhd|ltd|limited|llc|inc\.?|corp\.?|corporation|enterprise|enterprises|trading|company|co\.?|gmbh|plc|pte|sarl|restaurant|cafe|hotel|market|store|mart|shop)\b')
BAD=re.compile(r'(?i)\b(?:tax|invoice|receipt|welcome|thank|date|time|telephone|tel|phone|address|cashier|customer|branch|www|total|payment|vat|gst|reg\.?\s*no|order)\b')
ADDRESS=re.compile(r'(?i)\b(?:jalan|jln|street|road|avenue|floor|level|unit|lot|postcode|lorong)\b')
def merchant(views):
 pool=C.defaultdict(list)
 for k,v in views.items():
  w,h=v['size'];lines=geometry(v['words']);valid=[]
  for row in lines:
   t=' '.join(a[0] for a in row);y=sum(a[2]+a[4] for a in row)/(2*len(row)*h);hh=(max(a[4] for a in row)-min(a[2] for a in row))/h
   if y>.38 or not t.strip() or BAD.search(t) or ADDRESS.search(t):continue
   alpha=sum(c.isalpha() for c in t)/max(1,sum(c.isalnum() for c in t))
   if alpha<.7:continue
   valid.append((row,t,y,hh))
  for i,(row,t,y,hh) in enumerate(valid):
   texts=[(t,0.)]
   # Adjacent title lines only with coherent vertical spacing; avoid
   # arbitrary cross-line joins and address/phone lines.
   if i+1<len(valid):
    _,q,z,jh=valid[i+1]
    if 0<z-y<=2.5*max(.004,hh,jh) and len(t)+len(q)<100:texts.append((t+' '+q,-.08))
   # Business suffix may be followed by registration text; observed prefix only.
   for mat in CORP.finditer(t):
    if mat.end()<len(t) and len(t[:mat.end()])>=4:texts.append((t[:mat.end()],-.04))
   for s,pen in texts:
    name=m6.merchant_key(s)
    if not name or not any(c.isalpha() for c in name):continue
    score=.50+.35*(1-y)+min(.25,hh*6)+.28*bool(CORP.search(s))+pen-.08*bool(re.search(r'\d',s))
    pool[name].append((k,score,y))
 return {x:max(a[1] for a in obs)+.04*(len({a[0] for a in obs if abs(a[2]-max(obs,key=lambda z:z[1])[2])<=.04})-1) for x,obs in pool.items()}
def total_anchor(views):
 out=C.defaultdict(list)
 for k,v in views.items():
  rows=geometry(v['words'])
  for i,row in enumerate(rows):
   t=' '.join(x[0] for x in row)
   if not m15.TOTAL.search(t) or m15.ANTI.search(t):continue
   cue_positions=[j for j,x in enumerate(row) if m15.TOTAL.search(x[0])]
   if not cue_positions:continue
   # Whole cue phrase score, last printed amount after a cue, adjacent line fallback only if none.
   nums=[(j,src.exact_money(x[0].strip('$€£'))) for j,x in enumerate(row) if j>max(cue_positions)];nums=[(j,n) for j,n in nums if n is not None]
   same=bool(nums)
   if not nums and i+1<len(rows):
    nxt=rows[i+1];gap=min(x[2] for x in nxt)-max(x[4] for x in row)
    ht=max(x[4]-x[2] for x in row)
    if 0<=gap<=1.8*max(1,ht) and not m15.ANTI.search(' '.join(x[0] for x in nxt)):
     nums=[(j,n) for j,x in enumerate(nxt) if (n:=src.exact_money(x[0].strip('$€£'))) is not None]
   if not nums:continue
   j,n=nums[-1]
   sc=.45+.30*bool(m16.CUE_KIND.search(t))+.18*same+.05*(len(nums)==1)
   out[n].append((k,sc))
 return {n:max(s for k,s in obs)+.04*(len(set(k for k,s in obs))-1) for n,obs in out.items()}
def pred(views):
 b=m15.total_scan(views);s=m14.aggregate(views)['merchant'];a=total_anchor(views);m=merchant(views)
 # Alternative anchor output is diagnostic, not production selection;
 # fallback preserves original when no unambiguous cue value.
 return dict(base_total=b,anchor_total=a,base_seller=s,coherent_seller=m)
def measure(rows):
 out={k:C.Counter() for k in ('base_total','anchor_total','base_seller','coherent_seller')}
 for r in rows:
  p=pred(r['views'])
  for k,d in p.items():
   g=r['total'] if 'total' in k else r['seller'];base=p['base_total' if 'total' in k else 'base_seller'];v=m15.rank(d)
   if k=='anchor_total' and not d:v=m15.rank(base)
   c=out[k];c['n']+=g is not None;c['reach']+=g is not None and g in d;c['combined_reach']+=g is not None and (g in d or g in base);c['accepted']+=v is not None;c['correct']+=v is not None and v==g;c['wrong']+=v is not None and v!=g
 return {k:dict(c,f1=2*c['correct']/max(1,c['accepted']+c['n'])) for k,c in out.items()}
def paired(rows):
 c={f:C.Counter() for f in ('total','seller')}
 for r in rows:
  p=pred(r['views'])
  for f,k in [('total','anchor_total'),('seller','coherent_seller')]:
   g=r[f];a=p['base_'+f];b=p[k]
   x=m15.rank(a);y=m15.rank(b) if b or f=='seller' else x
   if g is None:continue
   c[f]['n']+=1;c[f]['rescues']+=x!=g and y==g;c[f]['regressions']+=x==g and y!=g
   c[f]['new_candidate']+=g in b and g not in a;c[f]['lost_candidate']+=g in a and g not in b
   c[f]['both_reach_wrong']+=g in a and g in b and x!=g and y!=g
 return {f:dict(v) for f,v in c.items()}
def sroie_rows(folder):
 out=[]
 for split,sha in sroie.SHA.items():
  p=folder/(split+'-00000-of-00001.parquet');assert sroie.sha_file(p)==sha
  tbl=pq.read_table(p,columns=['key','image_size','entities','words','bboxes'])
  for i,x in enumerate(tbl.to_pylist()):
   seller=m6.merchant_key(x['entities']['company']);total=src.exact_money(x['entities']['total']);sig=' '.join(sroie.norm(t) for t in x['words']);bad=bool(src.CONTACT.search(sig))
   out.append(dict(split=split,index=i,key=x['key'],seller=seller,total=total,bad=bad,sig=sroie.H(sig),template=sroie.H(re.sub(r'\d+','D',sig)),words=x['words'],boxes=x['bboxes'],size=[x['image_size']['width'],x['image_size']['height']]))
 return out
def sroie_fp(folder,cache):
 def raw():
  for split,sha in sroie.SHA.items():
   p=folder/(split+'-00000-of-00001.parquet');i=0
   for batch in pq.ParquetFile(p).iter_batches(batch_size=6,columns=['image']):
    for x in batch.to_pylist():yield split+':'+str(i),x['image']['bytes'];i+=1
 return m15.scan(raw(),cache/'sroie-fp.json')
def sroie_eval(folder,rows,cache,tess):
 # Prior same-source test, deliberately not fresh. Conservative merchant+template components.
 by=C.defaultdict(list);parent=list(range(len(rows)));seen={}
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,r in enumerate(rows):
  for k in ('seller','sig','template'):
   if not r[k]:continue
   a=(k,r[k])
   if a in seen:parent[root(i)]=root(seen[a])
   else:seen[a]=i
 for i,r in enumerate(rows):by[root(i)].append(r)
 selected=[]
 for g in by.values():
  test=[r for r in g if r['split']=='test' and not r['bad'] and r['total'] is not None and r['seller']]
  if test:selected.append(min(test,key=lambda r:m6.H(SEED+r['key'])))
 selected=sorted(selected,key=lambda r:m6.H(SEED+'sroie'+r['key']))[:40]
 seal=m6.digest([r['key'] for r in selected]);f=cache/'sroie-actual.jsonl';stored={}
 if f.exists():
  for l in f.read_text().splitlines():
   v=json.loads(l);stored[v['key']]=v
 p=folder/'test-00000-of-00001.parquet';ix={r['index']:r for r in selected};off=0
 for batch in pq.ParquetFile(p).iter_batches(batch_size=4,columns=['image']):
  for j,x in enumerate(batch.to_pylist()):
   r=ix.get(off+j)
   if r is None:continue
   key=m6.H(r['key'])
   if key in stored:continue
   with Image.open(BytesIO(x['image']['bytes'])) as im:v=m7.observe(im,tess,'eng')
   bad=any(src.CONTACT.search(' '.join(w['text'] for w in z['words'])) for z in v.values())
   a=dict(key=key,views=v,quarantine=bad);stored[key]=a
   with f.open('a') as o:o.write(m6.canon(a)+'\n')
  off+=batch.num_rows
  if len(stored)>=len(selected):break
 actual=[];reference=[]
 for r in selected:
  a=stored[m6.H(r['key'])]
  if a['quarantine']:continue
  label=dict(total=r['total'],seller=r['seller']);actual.append(dict(label,views=a['views']))
  ref=sroie.ref_tokens(r['words'],r['boxes'],r['size'])
  reference.append(dict(label,views={'reference':dict(words=ref,size=r['size'])}))
 return dict(seal=seal,selected=len(selected),scored=len(actual),actual=measure(actual),reference=measure(reference),actual_paired=paired(actual),reference_paired=paired(reference),limitations='Same exposed SROIE test source, not independent or new held claims. Reference OCR uses proportional subboxes, no actual per-field entity box. Privacy pattern screening local only.')
def rb_rows(root,rq,old,new):
 fam,rr,cr=src.source_overlap(rq,old,new,None);rows=[]
 with zipfile.ZipFile(root/'ReceiptBench_json_v1.zip') as z:
  es,_=src.members(z,{'.json'})
  for k,i in sorted(es.items()):
   d=json.loads(z.read(i));s=src.sellers(d);ro=src.roster(d['detail']);bad=bool(src.CONTACT.search(str(d)) or any(m6.H(x) in fam for x in s) or ro in rr or ro in cr)
   rows.append([k,s,ro,bad,src.exact_money(d['orig_total']),src.ordered_date(d['orig_invoice_time']),d['type'],[d['orig_total'],d['orig_invoice_time']],[]])
 return rows
def select(rows,eligible,exclude,seed,n,tag):
 by=C.defaultdict(list)
 for i in eligible:
  r=rows[i]
  if r[0] not in exclude:by[r[6]].append(r)
 for k in by:by[k].sort(key=lambda r:m6.H(seed+tag+r[0]))
 chosen=[]
 for j in range(n):
  k=sorted(by)[j%len(by)]
  if by[k]:chosen.append(by[k].pop(0))
 while len(chosen)<n:
  r=min((r for rr in by.values() for r in rr),key=lambda r:m6.H(seed+'fill'+r[0]));chosen.append(r);by[r[6]].remove(r)
 return chosen
def receiptbench(root,rq,old,new,p15,p16,p17,sr,fp_s,cache,tess):
 assert m6.sha_file(root/'ReceiptBench_image_v1.zip')==src.IMAGE_SHA and m6.sha_file(root/'ReceiptBench_json_v1.zip')==src.SHA
 rows=rb_rows(root,rq,old,new);fp=json.loads((p15/'rb-fp.json').read_text())
 others={k:json.loads((p15/f).read_text()) for k,f in [('cord','cord-fp.json'),('receiptqa','rq-fp.json'),('korie','korie-fp.json')]}
 eligible,a=m15.families(rows,fp,others)
 s15=json.loads((p15/'seal.json').read_text());assert a==s15['audit']
 exclude=set()
 for prior,seed,n,tag in [(p15,m15.SEED,36,'cohort'),(p16,m16.SEED,48,'held'),(p17,m17.SEED,48,'held')]:
  chosen=select(rows,eligible,exclude,seed,n,tag);s=json.loads((prior/'seal.json').read_text())
  assert m6.digest([r[0] for r in chosen])==s['selection']
  exclude.update(r[0] for r in chosen)
 assert len(exclude)==132
 # Newly reintroduced SROIE prior images and exact merchant-label families.
 sm={r['seller'] for r in sr if r['seller']}
 seller_matches=sum(any(x in sm for x in r[1]) for r in rows)
 flagged=[list(r) for r in rows]
 for r in flagged:r[3]=r[3] or any(x in sm for x in r[1])
 newix,aa=m15.families(flagged,fp,dict(others,sroie=fp_s))
 pool=[i for i in newix if rows[i][0] not in exclude]
 chosen=select(rows,pool,exclude,SEED,40,'held')
 seal=dict(seed=SEED,excluded_prior=len(exclude),same_group_old_eligible=len(eligible),new_eligible_total=len(newix),new_eligible_after_prior=len(pool),remaining_after=len(pool)-40,exact_sroie_seller_match_rows=seller_matches,quarantine=aa,selection=m6.digest([r[0] for r in chosen]),types=dict(C.Counter(r[6] for r in chosen)))
 f=cache/'rb-seal.json'
 if f.exists():assert json.loads(f.read_text())==seal
 else:f.write_text(m6.canon(seal)+'\n')
 # m15.observe uses separate cache directory and actual baseline only.
 rr=cache/'rb-ocr';rr.mkdir(exist_ok=True)
 obs=m15.observe(root,chosen,rr,tess);data=[dict(total=r[4],seller=r[1][0],views=o['views']) for r,o in zip(chosen,obs) if not o['quarantine']]
 return dict(seal=seal,scored=len(data),quarantined=len(chosen)-len(data),metrics=measure(data),paired=paired(data))
if __name__=='__main__':
 folder,root,old,new,rq,p15,p16,p17,cache,tess=map(Path,sys.argv[1:])
 sr=sroie_rows(folder);fp=sroie_fp(folder,cache);assert len(sr)==len(fp)==987
 a=sroie_eval(folder,sr,cache,tess);print('SROIE diagnostic done',file=sys.stderr,flush=True)
 b=receiptbench(root,rq,old,new,p15,p16,p17,sr,fp,cache,tess)
 print(json.dumps(dict(sroie=a,receiptbench=b,source_sha=sroie.SHA),sort_keys=True,indent=2))
