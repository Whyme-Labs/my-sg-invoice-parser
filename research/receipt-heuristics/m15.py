"""Local ReceiptBench held evaluation; no training, no raw/private exports."""
import collections as C, hashlib, json, math, re, sys, zipfile, itertools, statistics, random, os
from pathlib import Path
from io import BytesIO
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import m6,m7,m8,m14,receiptbench_intake as src,benchmark as b,m7_headers as hdr
from receipt import geometry,candidates,baseline
SEED='receiptbench-m15-2027-01-02'
EXT={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
KORIE_SHA='9ee798ddaea26a1727eba6956d78154c01fdd00242994ae1110fd7e979fbf66b'
def hash_image(data):
 raw=hashlib.sha256(data).hexdigest()
 try:
  with Image.open(BytesIO(data)) as im:
   if im.width*im.height>60_000_000:return raw,None,None
   im.draft('L',(64,64))
   im=ImageOps.exif_transpose(im)
   aspect=math.log(im.width/im.height)
   g=im.convert('L').resize((9,8),Image.Resampling.LANCZOS)
   v=list(g.getdata()); h=0
   for y in range(8):
    for x in range(8):h=(h<<1)|(v[y*9+x]>v[y*9+x+1])
   # Independent vertical gradient hash (128 bits in total).
   g=im.convert('L').resize((8,9),Image.Resampling.LANCZOS);v=list(g.getdata())
   for y in range(8):
    for x in range(8):h=(h<<1)|(v[y*8+x]>v[(y+1)*8+x])
   return raw,h,aspect
 except (ValueError,OSError,Image.DecompressionBombError):return raw,None,None
def scan(raws,cache):
 if cache.exists():return json.loads(cache.read_text())
 out=[]
 for k,data in raws:
  out.append([k,*hash_image(data)])
  if len(out)%500==0:print('fingerprints',cache.name,len(out),file=sys.stderr,flush=True)
 cache.write_text(m6.canon(out)+'\n');return out
def zip_raws(path):
 with zipfile.ZipFile(path) as z:
  es,dups=src.members(z,EXT);assert not dups
  for k,i in sorted(es.items()):yield k,z.read(i)
def parquet_raws(old,new):
 paths=[(next(old.glob(s+'*.parquet')),sha) for s,sha in b.SHA.items()]+[(new/m7.FILE,m7.SHA)]+[(new/f,sha) for f,sha in m8.FILES.items()]
 for p,sha in paths:
  assert m6.sha_file(p)==sha
  i=0
  for batch in pq.ParquetFile(p).iter_batches(batch_size=8,columns=['image']):
   for r in batch.to_pylist():
    yield p.name+':'+str(i),r['image']['bytes'];i+=1
def bands(h):
 # Seven disjoint bands, pigeonhole completeness for distance <=6.
 for i in range(7):
  n=18 if i<6 else 20
  yield i,(h>>(18*i))&((1<<n)-1)
def close(a,b):
 return a[2] is not None and b[2] is not None and abs(a[3]-b[3])<=.08 and (a[2]^b[2]).bit_count()<=6
def families(rows,fp,others):
 parents=list(range(len(rows)));stats=C.Counter();index={r[0]:i for i,r in enumerate(rows)}
 def root(i):
  while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
  return i
 def join(i,j):
  a,b=root(i),root(j)
  if a!=b:parents[a]=b
 keys={}
 for i,r in enumerate(rows):
  for k in [('seller',s) for s in r[1]]+([('roster',r[2])] if len(r[2])>=2 else []):
   if k in keys:join(i,keys[k])
   else:keys[k]=i
 stats['label_groups']=len({root(i) for i in range(len(rows))})
 # Cross-image exact SHA and near dHash candidates, no comparison against gold text.
 band=C.defaultdict(list); exact=C.defaultdict(list);allfp=[];extflags=set();decode_bad=set()
 for label,group in [*others.items(),('receiptbench',fp)]:
  for f in group:
   i=index[f[0]] if label=='receiptbench' else None
   if i is not None and f[2] is None:decode_bad.add(i)
   if i is not None:
    previous=set(exact[f[1]])
    if f[2] is not None:
     for v in bands(f[2]):previous.update(band[v])
    for j in previous:
     lab,g,ii=allfp[j]
     ex=f[1]==g[1];near=close(f,g)
     if not(ex or near):continue
     stats['exact_pairs' if ex else 'near_pairs']+=1
     if ii is None:extflags.add(i);stats['cross_'+lab]+=1
     else:join(i,ii)
   k=len(allfp);allfp.append((label,f,i));exact[f[1]].append(k)
   if f[2] is not None:
    for v in bands(f[2]):band[v].append(k)
 groups=C.defaultdict(list)
 for i in range(len(rows)):groups[root(i)].append(i)
 stats['visual_label_groups']=len(groups);stats['decode_failures']=len(decode_bad)
 stats['direct_cross_visual_rows']=len(extflags);stats['quarantined_components']=0;stats['quarantined_rows']=0
 eligible=[]
 for g in groups.values():
  if any(rows[i][3] or i in extflags or i in decode_bad for i in g):
   stats['quarantined_components']+=1;stats['quarantined_rows']+=len(g);continue
  # Require source original total, ordered date, exactly one normalized seller.
  items=[i for i in g if rows[i][4] is not None and rows[i][5] is not None and len(rows[i][1])==1]
  if items:eligible.append(min(items,key=lambda i:m6.H(SEED+rows[i][0])))
 stats['eligible_components']=len(eligible);return eligible,dict(stats)
def seal(root,old,new,rq,kor,cache):
 iz=root/'ReceiptBench_image_v1.zip';lz=root/'ReceiptBench_json_v1.zip'
 assert m6.sha_file(iz)==src.IMAGE_SHA and m6.sha_file(lz)==src.SHA
 assert m6.sha_file(rq/'test_images.zip')==m6.SHA['test_images.zip']
 assert m6.sha_file(kor/'detection-test.zip')==KORIE_SHA
 fam,rr,cr=src.source_overlap(rq,old,new,None);rows=[]
 with zipfile.ZipFile(lz) as z:
  es,dups=src.members(z,{'.json'});assert not dups
  for k,i in sorted(es.items()):
   d=json.loads(z.read(i));s=src.sellers(d);ro=src.roster(d['detail']);bad=bool(src.CONTACT.search(str(d)) or any(m6.H(x) in fam for x in s) or ro in rr or ro in cr)
   det=[(m8.name(x.get('content')),src.exact_money(x.get('amount'))) for x in d['detail'] if isinstance(x,dict)]
   rows.append([k,s,ro,bad,src.exact_money(d['orig_total']),src.ordered_date(d['orig_invoice_time']),d['type'],[d['orig_total'],d['orig_invoice_time']],[(a,v) for a,v in det if a and v is not None]])
 fp=scan(zip_raws(iz),cache/'rb-fp.json');assert [x[0] for x in fp]==[x[0] for x in rows]
 def rqraw():
  z,es=m6.image_map(rq)
  with z:
   for k,i in sorted(es.items()):yield k,z.read(i)
 others={'cord':scan(parquet_raws(old,new),cache/'cord-fp.json'),'receiptqa':scan(rqraw(),cache/'rq-fp.json'),'korie':scan(zip_raws(kor/'detection-test.zip'),cache/'korie-fp.json')}
 eligible,audit=families(rows,fp,others)
 by=C.defaultdict(list)
 for i in eligible:by[rows[i][6]].append(i)
 for t in by:by[t].sort(key=lambda i:m6.H(SEED+'cohort'+rows[i][0]))
 selected=[]
 # Stratified fixed quota, round robin to retain minority layouts. 36 families max.
 types=sorted(by)
 for j in range(36):
  t=types[j%len(types)]
  if by[t]:selected.append(by[t].pop(0))
 while len(selected)<36:
  available=[i for v in by.values() for i in v]
  if not available:break
  i=min(available,key=lambda i:m6.H(SEED+'fill'+rows[i][0]));selected.append(i);by[rows[i][6]].remove(i)
 chosen=[rows[i] for i in selected]
 summary=dict(seed=SEED,source_sha=[src.SHA,src.IMAGE_SHA],source_count=len(rows),previous_images={k:len(v) for k,v in others.items()},audit=audit,selected=len(chosen),types=dict(C.Counter(r[6] for r in chosen)),selection=m6.digest([r[0] for r in chosen]))
 s=cache/'seal.json'
 if s.exists():assert json.loads(s.read_text())==summary
 else:s.write_text(m6.canon(summary)+'\n')
 return chosen,summary
def header_candidates(views):
 raw=m14.aggregate(views);return raw
DATE=re.compile(r'(?<!\d)\d{1,4}[-./]\d{1,2}[-./]\d{1,4}(?!\d)')
TOTAL=re.compile(r'(?i)\b(?:grand total|amount due|total amount|total paid|balance due|total|fare total)\b')
ANTI=re.compile(r'(?i)\b(?:subtotal|sub total|tax|vat|change|cash|discount|tip|savings|item total|total items)\b')
def total_scan(views):
 pool=C.defaultdict(list)
 for k,v in views.items():
  for i,row in enumerate(geometry(v['words'])):
   s=' '.join(t[0] for t in row);c=bool(TOTAL.search(s));neg=bool(ANTI.search(s));y=sum(t[2]+t[4] for t in row)/(2*len(row)*v['size'][1])
   for j,t in enumerate(row):
    val=src.exact_money(t[0].strip('$€£'))
    if val is None:continue
    score=.15+.55*c-.45*neg+.10*y+.10*(j==len(row)-1)+.04*('.' in t[0])
    pool[val].append((k,score,y))
 return {v:max(x[1] for x in obs)+.08*(len({x[0] for x in obs})-1) for v,obs in pool.items()}
def detail_scan(words):
 out=[]
 for row in geometry(words):
  for j,t in enumerate(row):
   amt=src.exact_money(t[0].strip('$€£'))
   if amt is None or j==0:continue
   txt=' '.join(x[0] for x in row[:j])
   if TOTAL.search(txt) or ANTI.search(txt):continue
   name=m8.name(txt)
   if name:out.append((name,amt))
 return out
def rank(p):return max(p,key=lambda x:(p[x],str(x)),default=None)
def observe(root,rows,cache,tess):
 c=cache/'observations.jsonl';seen={}
 if c.exists():
  for l in c.read_text().splitlines():
   a=json.loads(l);seen[a['key']]=a
 with zipfile.ZipFile(root/'ReceiptBench_image_v1.zip') as z:
  es,_=src.members(z,EXT)
  for r in rows:
   key=m6.H(r[0])
   if key in seen:continue
   with Image.open(BytesIO(z.read(es[r[0]]))) as im:views=m7.observe(im,tess,'eng')
   bad=any(src.CONTACT.search(' '.join(w['text'] for w in v['words'])) for v in views.values())
   a=dict(key=key,views=views,quarantine=bad);seen[key]=a
   with c.open('a') as f:f.write(m6.canon(a)+'\n')
   if len(seen)%4==0:print('OCR acquired',len(seen),'/',len(rows),file=sys.stderr,flush=True)
 return [seen[m6.H(r[0])] for r in rows]
def metrics(rows,obs):
 out={k:{f:C.Counter() for f in ('total','date','seller')} for k in ('baseline','structural','selective')}
 items=C.Counter();quar=0;std_raw=C.Counter();records=[]
 for r,o in zip(rows,obs):
  if o['quarantine']:quar+=1;continue
  v=o['views'];gold={'total':r[4],'date':tuple(r[5]),'seller':r[1][0]}
  hh=hdr.candidates(dict(views=v));struct=header_candidates(v)
  def dates(x):return {d:s for k,s in x.items() if (d:=src.ordered_date(k))}
  h={'total':total_scan(v),'date':dates(struct['date']),'seller':struct['merchant']}
  base_total=baseline(candidates(v['block']['words'],v['block']['size']),'total_price')
  prior={'total':base_total,'date':rank(dates(hh['date'])),'seller':rank(hh['merchant'])}
  pred={f:rank(h[f]) for f in gold}
  selective={f:p if p is not None and h[f][p]>=.88 and (len(h[f])<2 or h[f][p]-sorted(h[f].values())[-2]>=.04) else None for f,p in pred.items()}
  records.append((gold,prior,pred,selective))
  for k,pp in [('baseline',prior),('structural',pred),('selective',selective)]:
   for f,x in pp.items():
    c=out[k][f];c['n']+=1;c['correct']+=x==gold[f];c['accepted']+=x is not None;c['wrong']+=x is not None and x!=gold[f];c['reach_union']+=gold[f] in h[f]
  target=C.Counter(tuple(t) for t in r[8]);p=C.Counter(detail_scan(v['block']['words']));q=C.Counter(detail_scan(v['sparse']['words']))
  union=p|q
  items['gold']+=sum(target.values());items['block_emitted']+=sum(p.values());items['block_exact']+=sum((p&target).values());items['union_reach']+=sum((union&target).values())
  # Only literal normalized field matching, not proof values printed.
  std_raw['scored']+=1
 def macro(idx,j):
  return statistics.mean(2*sum(records[i][j][f]==records[i][0][f] for i in idx)/max(1,len(idx)+sum(records[i][j][f] is not None for i in idx)) for f in ('total','date','seller'))
 methods=['baseline','structural','selective'];aggregate={}
 for j,k in enumerate(methods,1):
  aggregate[k]=dict(macro_f1=macro(range(len(records)),j),exact_records=sum(r[j]==r[0] for r in records))
 rng=random.Random(15);delta=[]
 if records:
  for _ in range(2000):
   ix=[rng.randrange(len(records)) for _ in records];delta.append(macro(ix,2)-macro(ix,1))
  delta.sort()
 return dict(selected=len(rows),quarantined=quar,aggregate=aggregate,structural_paired_bootstrap_95=[delta[50],delta[1949]] if delta else [],metrics={k:{f:dict(c,f1=2*c['correct']/max(1,c['n']+c['accepted'])) for f,c in fs.items()} for k,fs in out.items()},detail=dict(items),mean_ocr_seconds={k:statistics.mean(o['views'][k]['seconds'] for o in obs) for k in obs[0]['views']},ocr_failures=sum(v['failed'] for o in obs for v in o['views'].values()),limitations='Exact header normalization and same-row content/amount candidates; no proof of printed label or full line-item binding. Selective fixed not calibrated; privacy screen narrow; no source training.')
if __name__=='__main__':
 root,old,new,rq,kor,cache,tess=map(Path,sys.argv[1:8])
 rows,s=seal(root,old,new,rq,kor,cache);print('sealed',s['selected'],file=sys.stderr,flush=True)
 obs=observe(root,rows,cache,tess)
 print(json.dumps(dict(seal=s,results=metrics(rows,obs)),sort_keys=True,indent=2))
