"""Targeted OCR acquisition, original-pixel crops, fixed source-dev guard."""
import collections as C,json,sys,zipfile,re,statistics,random,math,time
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
import pyarrow.parquet as pq
import m16,m15,m14,m7,m6,m8,receiptbench_intake as src,benchmark as b
from receipt import geometry
SEED='receiptbench-m17-2027-01-02'
def reconstruct(root,old,new,rq,kor,p15,p16,cache):
 prev16,s16=m16.reconstruct(root,old,new,rq,kor,p15,p16)
 prev15,s15=m15.seal(root,old,new,rq,kor,p15)
 fam,rr,cr=src.source_overlap(rq,old,new,None);rows=[]
 with zipfile.ZipFile(root/'ReceiptBench_json_v1.zip') as z:
  es,dups=src.members(z,{'.json'});assert not dups
  for k,i in sorted(es.items()):
   d=json.loads(z.read(i));s=src.sellers(d);ro=src.roster(d['detail']);bad=bool(src.CONTACT.search(str(d)) or any(m6.H(x) in fam for x in s) or ro in rr or ro in cr)
   det=[(m8.name(x.get('content')),src.exact_money(x.get('amount'))) for x in d['detail'] if isinstance(x,dict)]
   rows.append([k,s,ro,bad,src.exact_money(d['orig_total']),src.ordered_date(d['orig_invoice_time']),d['type'],[d['orig_total'],d['orig_invoice_time']],[(a,v) for a,v in det if a and v is not None]])
 fp=json.loads((p15/'rb-fp.json').read_text());assert [x[0] for x in rows]==[x[0] for x in fp]
 others={k:json.loads((p15/f).read_text()) for k,f in [('cord','cord-fp.json'),('receiptqa','rq-fp.json'),('korie','korie-fp.json')]}
 ix,a=m15.families(rows,fp,others);assert a==s15['audit']
 excluded={r[0] for r in prev15+prev16};assert len(excluded)==84
 by=C.defaultdict(list)
 for i in ix:
  r=rows[i]
  if r[0] not in excluded:by[r[6]].append(r)
 assert sum(map(len,by.values()))==1656
 for t in by:by[t].sort(key=lambda r:m6.H(SEED+'held'+r[0]))
 chosen=[]
 for j in range(48):
  t=sorted(by)[j%len(by)]
  if by[t]:chosen.append(by[t].pop(0))
 while len(chosen)<48:
  r=min((r for rr in by.values() for r in rr),key=lambda r:m6.H(SEED+'fill'+r[0]));chosen.append(r);by[r[6]].remove(r)
 seal=dict(seed=SEED,prior_m15=s15['selection'],prior_m16=s16['selection'],excluded=len(excluded),remaining_after=1608,selected=len(chosen),types=dict(C.Counter(r[6] for r in chosen)),selection=m6.digest([r[0] for r in chosen]))
 p=cache/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 return chosen,seal
def targets(views):
 v=views['block'];w,h=v['size'];found=[]
 # Region proposals come solely from prior OCR line cues.
 for k,v in views.items():
  for row in geometry(v['words']):
   s=' '.join(t[0] for t in row);strong=bool(m16.CUE_KIND.search(s));generic=bool(m15.TOTAL.search(s))
   if not(strong or generic) or m15.ANTI.search(s):continue
   y0=min(t[2] for t in row)/h;y1=max(t[4] for t in row)/h;hh=max(.006,y1-y0)
   if hh>.12:continue
   cy=(y0+y1)/2
   # Include cue and immediate vertically adjacent text; no gold region.
   q=(int(strong)*3+int(generic),int(k=='block'),cy)
   box=(0.,max(0.,y0-1.1*hh),1.,min(1.,y1+1.3*hh))
   if box[3]-box[1]<=.25:found.append((q,box))
 out=[]
 for _,box in sorted(found,reverse=True):
  if any(max(0,min(box[3],x[3])-max(box[1],x[1]))>.25*min(box[3]-box[1],x[3]-x[1]) for x in out):continue
  out.append(box)
  if len(out)==2:break
 # One observed-layout fallback bottom band if no amount label located.
 if not out:out=[(0.,.63,1.,1.)]
 return out
def crop_read(im,box,parent,tess,psm):
 # Map normalized regions to original EXIF-corrected pixels before down/upscale.
 w,h=im.size;pix=(int(box[0]*w),int(box[1]*h),min(w,math.ceil(box[2]*w)),min(h,math.ceil(box[3]*h)))
 c=im.crop(pix);c=ImageOps.autocontrast(c.convert('L'),cutoff=1)
 scale=min(2.,2400/max(c.size));c=c.resize((max(1,round(c.width*scale)),max(1,round(c.height*scale))),Image.Resampling.LANCZOS) if scale!=1 else c
 words,bad,seconds=m6.ocr(c,psm,'eng',tess)
 normbox=(pix[0]/w*parent[0],pix[1]/h*parent[1],pix[2]/w*parent[0],pix[3]/h*parent[1])
 mapped=[]
 for t in words:
  a=dict(t)
  for k in ('x1','x2'):a[k]=normbox[0]+t[k]*(normbox[2]-normbox[0])/c.width
  for k in ('y1','y2'):a[k]=normbox[1]+t[k]*(normbox[3]-normbox[1])/c.height
  if normbox[0]<=a['x1']<a['x2']<=normbox[2]+.01 and normbox[1]<=a['y1']<a['y2']<=normbox[3]+.01:mapped.append(a)
 return dict(words=mapped,size=list(parent),failed=bad,seconds=seconds,region=box)
def acquire(im,views,tess,header=True):
 im=ImageOps.exif_transpose(im).convert('RGB');p=views['block']['size'];out={}
 for i,box in enumerate(targets(views)):out['amount'+str(i)]=crop_read(im,box,p,tess,6)
 if header:out['header']=crop_read(im,(0.,0.,1.,.34),p,tess,6)
 return out
def guard(base,extra,mode):
 p=m15.rank(base);q=m15.rank(extra)
 if mode=='base' or q is None:return p
 if mode=='union':
  u=dict(base)
  # Avoid counting duplicate views as independent votes.
  for v,s in extra.items():u[v]=max(u.get(v,0),s)
  return m15.rank(u)
 # Explicit field-preserving switch: crop has a strong cue and sufficiently
 # weak baseline. No learned confidence claim.
 if p is None:return q if extra[q]>=.72 else None
 if p==q:return p
 if mode=='weak72' and extra[q]>=.72 and base[p]<.70:return q
 if mode=='weak80' and extra[q]>=.80 and base[p]<.70:return q
 if mode=='margin' and extra[q]>=.72 and extra[q]>=base[p]+.12:return q
 return p
MODES=('base','union','weak72','weak80','margin')
def measure(rows,mode):
 n=0;accepted=correct=wrong=reach=union=rescues=regressions=0
 for r in rows:
  g=r['gold'];b=m15.total_scan(r['views']);a=m15.total_scan({k:v for k,v in r['extra'].items() if k.startswith('amount')})
  p=guard(b,a,mode);v=guard(b,a,'base')
  if g is None:continue
  n+=1;accepted+=p is not None;correct+=p==g;wrong+=p is not None and p!=g;reach+=g in b;union+=g in b or g in a;rescues+=v!=g and p==g;regressions+=v==g and p!=g
 return dict(n=n,accepted=accepted,correct=correct,wrong=wrong,base_reach=reach,union_reach=union,rescues=rescues,regressions=regressions,f1=2*correct/max(1,n+accepted))
def cord_dev(old,new,prior,cache,tess):
 ds=[]
 for s,sha in b.SHA.items():
  p=next(old.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;ds+=m7.load_rows(p,s)
 p=new/m7.FILE;assert m6.sha_file(p)==m7.SHA
 parts,seal=m7.freeze(ds,m7.load_rows(p,'new'));assert seal==json.loads((prior/'seal.json').read_text())
 dev=json.loads((prior/'dev.json').read_text());assert [r['key'] for r in dev]==[r['key'] for r in parts['dev']]
 f=cache/'dev-acquisition.json'
 if f.exists():return json.loads(f.read_text())
 index={r['index']:v for r,v in zip(parts['dev'],dev)};found={};off=0
 for batch in pq.ParquetFile(p).iter_batches(batch_size=4,columns=['image']):
  for j,x in enumerate(batch.to_pylist()):
   if off+j not in index:continue
   r=index[off+j]
   with Image.open(BytesIO(x['image']['bytes'])) as im:extra=acquire(im,r['views'],tess,False)
   found[r['key']]=dict(key=r['key'],gold=r['target']['total_price'],views=r['views'],extra=extra)
  off+=batch.num_rows
 rows=[found[x['key']] for x in dev];f.write_text(m6.canon(rows)+'\n');return rows
def target_observe(root,rows,cache,tess):
 f=cache/'observations.jsonl';seen={}
 if f.exists():
  for l in f.read_text().splitlines():
   r=json.loads(l);seen[r['key']]=r
 with zipfile.ZipFile(root/'ReceiptBench_image_v1.zip') as z:
  es,_=src.members(z,m15.EXT)
  for r in rows:
   key=m6.H(r[0])
   if key in seen:continue
   with Image.open(BytesIO(z.read(es[r[0]]))) as im:
    v=m7.observe(im,tess,'eng');extra=acquire(im,v,tess,True)
   bad=any(src.CONTACT.search(' '.join(w['text'] for w in a['words'])) for a in list(v.values())+list(extra.values()))
   x=dict(key=key,gold=r[4],seller=r[1][0],views=v,extra=extra,quarantine=bad);seen[key]=x
   with f.open('a') as p:p.write(m6.canon(x)+'\n')
   if len(seen)%4==0:print('target acquired',len(seen),'/',len(rows),file=sys.stderr,flush=True)
 return [seen[m6.H(r[0])] for r in rows]
def header(rows):
 c=C.Counter()
 for r in rows:
  a=m14.aggregate(r['views'])['merchant'];d=m14.aggregate(dict(r['views'],header=r['extra']['header']))['merchant']
  g=r['seller'];x=m15.rank(a);y=m15.rank(d)
  c['n']+=1;c['base_reach']+=g in a;c['crop_reach']+=g in d;c['base_correct']+=x==g;c['crop_correct']+=y==g;c['rescues']+=x!=g and y==g;c['regressions']+=x==g and y!=g
  c['base_accepted']+=x is not None;c['crop_accepted']+=y is not None
 return dict(c)
def run(root,old,new,rq,kor,p15,p16,cache,tess,prior):
 dev=cord_dev(old,new,prior,cache,tess);d={k:measure(dev,k) for k in MODES}
 # Developing on CORD only. Keep baseline on a tie.
 best=max(MODES,key=lambda k:(d[k]['f1'],k=='base',-MODES.index(k)))
 policy=dict(selected=best,dev=d,dev_n=len(dev),dev_sha=m6.sha_file(cache/'dev-acquisition.json'))
 f=cache/'policy.json'
 if f.exists():assert json.loads(f.read_text())==policy
 else:f.write_text(m6.canon(policy)+'\n')
 rows,seal=reconstruct(root,old,new,rq,kor,p15,p16,cache)
 obs=target_observe(root,rows,cache,tess);kept=[r for r in obs if not r['quarantine']]
 stats={k:measure(kept,k) for k in MODES}
 # Paired bootstrap for all fixed variants, no selection on held.
 gold=[r['gold'] for r in kept];base=[];alternates={k:[] for k in MODES}
 for r in kept:
  b=m15.total_scan(r['views']);a=m15.total_scan({k:v for k,v in r['extra'].items() if k.startswith('amount')})
  base.append(guard(b,a,'base'))
  for k in MODES:alternates[k].append(guard(b,a,k))
 def f1(p,ii):return 2*sum(p[i] is not None and p[i]==gold[i] for i in ii)/max(1,len(ii)+sum(p[i] is not None for i in ii))
 rng=random.Random(17);ds={k:[] for k in MODES}
 for _ in range(2000):
  ii=[rng.randrange(len(gold)) for _ in gold];b=f1(base,ii)
  for k in MODES:ds[k].append(f1(alternates[k],ii)-b)
 pair={k:[sorted(v)[50],sorted(v)[1949]] for k,v in ds.items()}
 return dict(seal=seal,policy=policy,scored=len(kept),quarantine=len(obs)-len(kept),metrics=stats,paired_bootstrap_delta95=pair,header=header(kept),calls=dict(extra_count=sum(len(r['extra']) for r in obs),extra_failed=sum(v['failed'] for r in obs for v in r['extra'].values()),mean_extra_seconds=statistics.mean(sum(v['seconds'] for v in r['extra'].values()) for r in obs),mean_base_seconds=statistics.mean(sum(v['seconds'] for v in r['views'].values()) for r in obs)),limitations='Original labels not independently verified printed, local research only; fixed CORD dev selection, alternate modes and merchant header diagnostic not promoted. Overlapping OCR views are not independent evidence.')
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
