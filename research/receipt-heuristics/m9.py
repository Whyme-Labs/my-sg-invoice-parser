"""M9: bounded actual-image row reread; no gold at acquisition or prediction."""
import collections as C, sys,json,statistics,math,time
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image,ImageOps,ImageFilter
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parent))
import m8,m7,m6,benchmark as b
from receipt import geometry
VIEWS=('block','sparse','contrast','reread')
SEED='receipt-m9-acquisition-v1'
def freeze(oldfolder,newfolder):
 old=[]
 for s,sha in b.SHA.items():
  p=next(oldfolder.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;old+=m7.load_rows(p,s)
 p=newfolder/m7.FILE;assert m6.sha_file(p)==m7.SHA;old+=m7.load_rows(p,'m7')
 new=[]
 for f,sha in m8.FILES.items():
  p=newfolder/f;assert m6.sha_file(p)==sha;new+=m8.load_file(p,f)
 pool=old+new;parent=list(range(len(pool)))
 def find(i):
  while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,r in enumerate(pool):
  for j in range(i):
   if m7.related(r,pool[j]):parent[find(i)]=find(j)
 by=C.defaultdict(list)
 for i,r in enumerate(pool):by[find(i)].append((i,r))
 eligible=[]
 for g in by.values():
  fresh=[r for i,r in g if i>=len(old)]
  if fresh and not any(i<len(old) for i,r in g):eligible.append(min(fresh,key=lambda r:m6.H(m8.SEED+r['key'])))
 eligible.sort(key=lambda r:m6.H(m8.SEED+'family'+r['key']))
 assert len(eligible)==340
 base={s:m6.digest([r['key'] for r in eligible[a:z]]) for s,a,z in [('train',0,80),('dev',80,104),('test',104,144)]}
 remaining=sorted(eligible[144:],key=lambda r:m6.H(SEED+r['key']))
 parts={'dev':remaining[:24],'test':remaining[24:64]}
 seal=dict(seed=SEED,previous=base,remaining_before=196,remaining_after=132,source_sha=m8.FILES,
           selection={s:m6.digest([r['key'] for r in rr]) for s,rr in parts.items()},
           labels={s:m6.digest([r['items'] for r in rr]) for s,rr in parts.items()},counts={s:len(rr) for s,rr in parts.items()})
 return parts,seal
def standardized(im):
 # Estimate small skew using horizontal ink projection on a reduced image, bounded search.
 g=ImageOps.autocontrast(im.convert('L'),cutoff=1)
 thumb=g.copy();thumb.thumbnail((480,760))
 def score(a):
  v=np.asarray(thumb.rotate(a,fillcolor=255,resample=Image.Resampling.BILINEAR),dtype=np.float32)
  ink=np.maximum(0,180-v)/180
  profile=ink.mean(axis=1)
  return float(np.mean(np.diff(profile)**2))
 base=score(0);best=max((score(a),-abs(a),a) for a in (-4,-3,-2,-1,0,1,2,3,4))
 angle=best[2] if best[0]>1.12*base else 0
 g=g.rotate(angle,fillcolor=255,resample=Image.Resampling.BICUBIC) if angle else g
 return g,angle
def row_quality(words):
 # Score only observable pattern: useful letters and explicit numeric tokens, penalties for noise.
 texts=[x['text'] for x in words]
 nums=sum(m6.qmoney(t) is not None for t in texts)
 alpha=sum(sum(c.isalpha() for c in t) for t in texts)
 noise=sum(not any(c.isalnum() for c in t) for t in texts)
 return (min(nums,3)*2+min(alpha,35)/7-noise*.7,nums,alpha)
def row_targets(words,size,limit=6):
 rows=geometry(words);w,h=size;out=[]
 if not rows:return []
 centers=[sum((t[2]+t[4])/2 for t in row)/len(row) for row in rows]
 for i,row in enumerate(rows):
  top=min(t[2] for t in row);bottom=max(t[4] for t in row);hh=max(1,bottom-top)
  if not .06*h<centers[i]<.88*h:continue
  txt=' '.join(t[0] for t in row)
  if m8.SUMMARY.search(txt):continue
  nums=sum(m6.qmoney(t[0]) is not None for t in row);alpha=sum(sum(c.isalpha() for c in t[0]) for t in row)
  if not (nums or alpha>=3):continue
  y0=max(0,top-.22*hh,(centers[i-1]+centers[i])/2 if i else 0)
  y1=min(h,bottom+.22*hh,(centers[i]+centers[i+1])/2 if i+1<len(rows) else h)
  if y1-y0<5:continue
  priority=(int(nums>0 and alpha>0)*3+int(nums>0)+int(hh<24)+int(len(row)<=3),-i)
  out.append((priority,(0,math.floor(y0),w,math.ceil(y1))))
 return [x[1] for x in sorted(out,reverse=True)[:limit]]
def map_crop(words,box,size):
 x,y,x2,y2=box;w,h=size
 out=[]
 for t in words:
  d=dict(text=t['text'],x1=x+t['x1']*(x2-x)/w,y1=y+t['y1']*(y2-y)/h,x2=x+t['x2']*(x2-x)/w,y2=y+t['y2']*(y2-y)/h)
  if x<=d['x1']<d['x2']<=x2+.01 and y<=d['y1']<d['y2']<=y2+.01:out.append(d)
 return out
def acquire(im,tess,lang='eng'):
 im=m6.base_image(im);views=m7.observe(im,tess,lang)
 prep_start=time.perf_counter();g,angle=standardized(im);prep=time.perf_counter()-prep_start
 words,failed,sec=m6.ocr(g,4,lang,tess)
 views['contrast']=dict(words=words,size=g.size,failed=failed,seconds=sec+prep)
 # PSM7 on bounded row strips; replace each strip only with a strictly more plausible observed transcription.
 merged=list(words);seconds=0.;fails=0;rescans=0;replaced=0
 for box in row_targets(words,g.size):
  start=time.perf_counter();crop=g.crop(box);scale=min(3.,max(1.2,48./max(1,crop.height)))
  scale=min(scale,3200/crop.width)
  crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
  # Padded strip keeps adjacent rows excluded; mapping uses unpadded actual crop size.
  cw,ch=crop.size
  nw,fail,ss=m6.ocr(crop,7,lang,tess);seconds+=time.perf_counter()-start;fails+=int(fail);rescans+=1
  mapped=map_crop(nw,box,(cw,ch)) if not fail else []
  original=[t for t in merged if box[1]<=(t['y1']+t['y2'])/2<box[3]]
  if mapped and row_quality(mapped)>row_quality(original):
   merged=[t for t in merged if t not in original]+mapped;replaced+=1
 views['reread']=dict(words=merged,size=g.size,failed=False,seconds=seconds)
 return views,dict(angle=angle,crops=rescans,replaced=replaced,crop_failures=fails)
def cache(rows,newfolder,tess,path):
 if path.exists():
  out=json.loads(path.read_text());assert [r['key'] for r in out]==[r['key'] for r in rows] and [r['gold'] for r in out]==[r['items'] for r in rows];return out
 chosen={(r['file'],r['index']):r for r in rows};out={}
 for f in m8.FILES:
  offset=0;want={i:r for (file,i),r in chosen.items() if file==f}
  for batch in pq.ParquetFile(newfolder/f).iter_batches(batch_size=4,columns=['image']):
   for j,x in enumerate(batch.to_pylist()):
    r=want.get(offset+j)
    if r is None:continue
    with Image.open(BytesIO(x['image']['bytes'])) as im:v,a=acquire(im,tess)
    out[r['key']]=dict(key=r['key'],gold=r['items'],views=v,acquisition=a)
    if len(out)%4==0:print(path.stem,len(out),'/',len(rows),file=sys.stderr,flush=True)
   offset+=batch.num_rows
 assert len(out)==len(rows)
 result=[out[r['key']] for r in rows];path.write_text(m6.canon(result)+'\n');return result
def outputs(rows,model,cuts):
 out=[]
 for r in rows:
  preds={}
  for v in VIEWS:
   obs,probs=m8.probs(r,v,{'linear':model});preds[v]=m8.reconstruct(obs,probs.get('linear',[]),'linear',cuts,True)
  out.append(preds)
 return out
def confidence(pr):
 vals=[x for row in pr for x in row['confidence'].values()]
 return (sum(vals)/len(vals) if vals else 0.)*min(1,len(pr)/2)
def select(p,policy):
 if policy in VIEWS:return policy
 # Use extra selected view only when the row completeness/role confidence surpasses frozen margin.
 name,margin=policy.split(':');return name if confidence(p[name])>confidence(p['sparse'])+float(margin) else 'sparse'
def scoreboard(rows,p):
 opts=list(VIEWS)+[f'{v}:{m}' for v in ('contrast','reread') for m in (0,.05,.10,.20)]
 return {opt:m8.metrics(rows,[a[select(a,opt)] for a in p]) for opt in opts}
def paired(rows,ps,alt):
 o={}
 for f in m8.FIELDS:
  rescue=regress=0
  for r,p in zip(rows,ps):
   gold=C.Counter(x[f] for x in r['gold'] if x[f] is not None)
   def correct(v):return gold&C.Counter(x['value'][f] for x in p[v] if x['value'][f] is not None)
   before,after=correct('sparse'),correct(select(p,alt));rescue+=sum((after-before).values());regress+=sum((before-after).values())
  o[f]=dict(rescued_count=rescue,regressed_count=regress)
 return o
def run(old,new,prior,private,tess):
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 parts,seal=freeze(old,new);assert seal['previous']==json.loads((prior/'seal.json').read_text())['selection']
 private.mkdir(exist_ok=True);f=private/'seal.json'
 if f.exists():assert json.loads(f.read_text())==seal
 else:f.write_text(m6.canon(seal)+'\n')
 train=json.loads((prior/'train.json').read_text());assert m6.digest([r['key'] for r in train])==seal['previous']['train']
 model=m8.fit(train,'linear');cuts=json.loads((prior/'policy.json').read_text())['chosen']['field_specific'][2]
 dev=cache(parts['dev'],new,tess,private/'dev.json');dp=outputs(dev,model,cuts);scores=scoreboard(dev,dp)
 # Prefer baseline on ties; confidence margins selected exclusively on fresh development.
 best=max(scores,key=lambda x:(scores[x]['macro_f1'],scores[x]['tuple_metrics']['full_tuple_f1'],x=='sparse',x))
 policy=dict(champion=best,cuts=cuts,dev_scores=scores)
 pp=private/'policy.json'
 if pp.exists():assert json.loads(pp.read_text())==policy
 else:pp.write_text(m6.canon(policy)+'\n')
 print('frozen policy:',best,file=sys.stderr,flush=True)
 test=cache(parts['test'],new,tess,private/'test.json');tp=outputs(test,model,cuts)
 ts=scoreboard(test,tp)
 latency={v:statistics.mean(r['views'][v]['seconds'] for r in test) for v in VIEWS}
 # All acquired views measured; hypothetical adaptive selection still requires acquisition before choice.
 return dict(seal=seal,policy=policy,test=ts,paired={p:paired(test,tp,p) for p in ('contrast','reread',best)},
  reach={'+'.join(v):m8.reach(test,v) for v in [('block','sparse'),('block','sparse','contrast'),VIEWS]},
  mean_seconds=latency,record_gate={str(t):m8.metrics(test,[pr if confidence(pr)>=t else [] for pr in [p[select(p,best)] for p in tp]])['record'] for t in (.0,.4,.6,.8,.95)},acquisition=dict(crops=sum(r['acquisition']['crops'] for r in test),replaced=sum(r['acquisition']['replaced'] for r in test),crop_failures=sum(r['acquisition']['crop_failures'] for r in test),deskewed=sum(r['acquisition']['angle']!=0 for r in test),selected=C.Counter(select(p,best) for p in tp),
  failed_views=sum(r['views'][v]['failed'] for r in test for v in VIEWS)))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
