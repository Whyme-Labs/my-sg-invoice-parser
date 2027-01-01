"""M10: ink-band proposals independent of OCR, bounded crops, complementary word fusion."""
import collections as C,sys,json,math,statistics,time
from pathlib import Path
from io import BytesIO
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
import pyarrow.parquet as pq
import m8,m9,m7,m6,benchmark as b
SEED='receipt-m10-ink-bands-v1'
VIEWS=('block','sparse','contrast','projection','fusion')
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
 el=[]
 for g in by.values():
  fresh=[r for i,r in g if i>=len(old)]
  if fresh and not any(i<len(old) for i,r in g):el.append(min(fresh,key=lambda r:m6.H(m8.SEED+r['key'])))
 el.sort(key=lambda r:m6.H(m8.SEED+'family'+r['key']));assert len(el)==340
 m8sel={s:m6.digest([r['key'] for r in el[a:z]]) for s,a,z in [('train',0,80),('dev',80,104),('test',104,144)]}
 remaining=sorted(el[144:],key=lambda r:m6.H(m9.SEED+r['key']))
 m9sel={s:m6.digest([r['key'] for r in remaining[a:z]]) for s,a,z in [('dev',0,24),('test',24,64)]}
 remaining=sorted(remaining[64:],key=lambda r:m6.H(SEED+r['key']));assert len(remaining)==132
 parts={'dev':remaining[:24],'test':remaining[60:96]}
 seal=dict(seed=SEED,m8=m8sel,m9=m9sel,remaining_before=132,remaining_after=36,aborted_held_quarantine=36,aborted_held_selection=m6.digest([r['key'] for r in remaining[24:60]]),source_sha=m8.FILES,
   selection={s:m6.digest([r['key'] for r in rr]) for s,rr in parts.items()},
   labels={s:m6.digest([r['items'] for r in rr]) for s,rr in parts.items()},counts={s:len(rr) for s,rr in parts.items()})
 return parts,seal
def bands(im):
 # Pure image proposals. Bounded downsample, local background removal, small connected ink components.
 g=im.convert('L');g.thumbnail((900,1800),Image.Resampling.BILINEAR)
 a=np.asarray(g,dtype=np.float32);h,w=a.shape
 if min(h,w)<20:return []
 blur=ndi.uniform_filter(a,size=max(9,int(w*.035)//2*2+1))
 ink=(a<210)&(a<blur-11)
 lab,n=ndi.label(ink,structure=np.ones((3,3),dtype=np.uint8));objs=ndi.find_objects(lab)
 glyphs=[]
 for j,o in enumerate(objs):
  if o is None:continue
  yy,xx=o;hh=yy.stop-yy.start;ww=xx.stop-xx.start
  if not (2<=hh<=max(10,min(h*.07,w*.08)) and 1<=ww<=w*.20):continue
  if hh/ww>12 or ww/hh>12:continue
  area=int(np.count_nonzero(lab[o]==j+1))
  if area<4 or area/(hh*ww)<.10:continue
  if not .02*w<=(xx.start+xx.stop)/2<=.98*w:continue
  glyphs.append((xx.start,yy.start,xx.stop,yy.stop,area))
 if not glyphs:return []
 # Typical text height from component distribution; punctuation smaller than typical retained in row padding.
 med=max(3.,float(np.median([x[3]-x[1] for x in glyphs])))
 prof=np.zeros(h+1,dtype=float)
 for x,y,x2,y2,area in glyphs:
  if y2-y>=max(2,med*.35):prof[y]+=min(x2-x,med*2);prof[y2]-=min(x2-x,med*2)
 v=np.cumsum(prof[:-1]);active=v>=max(3.,med*.5)
 active=ndi.binary_closing(active,structure=np.ones(max(1,int(med*.20)),dtype=bool))
 intervals=[];starts=np.where(np.diff(np.r_[False,active,False])==1)[0]
 for y0,y1 in zip(starts[::2],starts[1::2]):
  if y1-y0<max(2,med*.30) or y1-y0>med*3.2:continue
  hits=[k for k in glyphs if y0<=(k[1]+k[3])/2<y1]
  if len(hits)<3:continue
  lo=max(0,min(k[1] for k in hits)-max(2,int(med*.28)));hi=min(h,max(k[3] for k in hits)+max(2,int(med*.28)))
  if (hi-lo)>med*3.7:continue
  xlo=max(0,min(k[0] for k in hits)-int(med));xhi=min(w,max(k[2] for k in hits)+int(med))
  if xhi-xlo<med*2:continue
  intervals.append([lo,hi,xlo,xhi,len(hits),float(np.sum(v[y0:y1])),med])
 # Clip overlapping vertical padding at the gap midpoint; never duplicate pixels across crops.
 intervals.sort()
 for i in range(len(intervals)-1):
  a1,b1=intervals[i],intervals[i+1]
  if a1[1]>b1[0]:
   mid=(a1[1]+b1[0])//2;a1[1]=mid;b1[0]=mid
 out=[]
 for lo,hi,xlo,xhi,count,density,med in intervals:
  if hi<=lo:continue
  box=(max(0,round(xlo*im.width/w)),max(0,round(lo*im.height/h)),min(im.width,round(xhi*im.width/w)),min(im.height,round(hi*im.height/h)))
  if box[2]>box[0] and box[3]>box[1]:out.append(dict(box=box,glyphs=count,density=density,median_height=med*im.height/h))
 return out
def within(t,box):
 x=(t['x1']+t['x2'])/2;y=(t['y1']+t['y2'])/2
 return box[0]<=x<box[2] and box[1]<=y<box[3]
def choose_bands(props,observed,size,limit=8):
 # Independent geometry proposes all bands; prioritize plausible undercovered bands. No annotation inputs.
 w,h=size;opts=[]
 for p in props:
  b=p['box'];y=(b[1]+b[3])/2/h;words=[t for t in observed if within(t,b)]
  if not .035<y<.94:continue
  chars=sum(sum(c.isalnum() for c in t['text']) for t in words)
  coverage=min(2.,chars/max(1,p['glyphs']))
  missing=int(not words)
  nums=sum(m6.qmoney(t['text']) is not None for t in words)
  priority=2*missing+max(0.,1-coverage)+.3*int(.12<y<.78)+.15*int(nums>0)+.1*min(1,p['glyphs']/12)
  opts.append((priority,-b[1],p,missing))
 return [(x[2],x[3]) for x in sorted(opts,key=lambda x:(x[0],x[1]),reverse=True)[:limit]]
def overlap(a,b):
 x=max(0,min(a['x2'],b['x2'])-max(a['x1'],b['x1']))
 y=max(0,min(a['y2'],b['y2'])-max(a['y1'],b['y1']))
 ar=(a['x2']-a['x1'])*(a['y2']-a['y1']);br=(b['x2']-b['x1'])*(b['y2']-b['y1'])
 return x*y/max(1,min(ar,br))
def merge_band(old,new,box):
 # Row replacement with quality check; complementary union copies only non-overlapping observed tokens.
 inside=[t for t in old if within(t,box)];outside=[t for t in old if not within(t,box)]
 prefer_new=bool(new) and m9.row_quality(new)>m9.row_quality(inside)
 primary,secondary=(new,inside) if prefer_new else (inside,new)
 added=[]
 for t in secondary:
  if any(overlap(t,q)>.18 for q in primary+added):continue
  if not any(c.isalnum() for c in t['text']):continue
  # Near center duplicates with slight OCR shifts refused.
  if any(m8.name(t['text'])==m8.name(q['text']) and m8.name(t['text']) is not None and abs((t['x1']+t['x2']-q['x1']-q['x2'])/2)<max(4,(t['x2']-t['x1'])*.75) for q in primary+added):continue
  added.append(t)
 return outside+list(primary),outside+list(primary)+added,prefer_new,len(added)
def acquire(im,tess,lang='eng'):
 im=m6.base_image(im);views=m7.observe(im,tess,lang);start=time.perf_counter();g,angle=m9.standardized(im);prep=time.perf_counter()-start
 words,failed,sec=m6.ocr(g,4,lang,tess);views['contrast']=dict(words=words,size=g.size,failed=failed,seconds=sec+prep)
 start=time.perf_counter();props=bands(g);sel=choose_bands(props,words,g.size);seg=time.perf_counter()-start
 a=list(words);f=list(words);cost=seg;fails=missing=replace=added=nonempty=0
 for p,absent in sel:
  box=p['box'];start=time.perf_counter()
  crop=g.crop(box);scale=min(3.,max(1.,52./max(1,crop.height)),3200/crop.width)
  crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
  cw,ch=crop.size
  # Pad strip for edge character recognition; remove padding before inverse map and reject out-of-bounds tokens.
  pad=max(4,round(ch*.10));from PIL import ImageOps
  pimg=ImageOps.expand(crop,border=pad,fill=255)
  nw,fail,_=m6.ocr(pimg,7,lang,tess);cost+=time.perf_counter()-start;fails+=int(fail);missing+=absent
  if fail:continue
  ww=[]
  for t in nw:
   d=dict(t,x1=max(0,t['x1']-pad),y1=max(0,t['y1']-pad),x2=min(cw,t['x2']-pad),y2=min(ch,t['y2']-pad))
   if d['x2']>d['x1'] and d['y2']>d['y1']:ww.append(d)
  mapped=m9.map_crop(ww,box,(cw,ch));nonempty+=bool(mapped)
  a,_,r,_=merge_band(a,mapped,box);_,f,_,ad=merge_band(f,mapped,box);replace+=r;added+=ad
 views['projection']=dict(words=a,size=g.size,failed=False,seconds=cost)
 views['fusion']=dict(words=f,size=g.size,failed=False,seconds=0.)
 return views,dict(angle=angle,proposed=len(props),crops=len(sel),missing_observed=missing,replaced=replace,complement_tokens=added,nonempty_crops=nonempty,crop_failures=fails,seg_seconds=seg)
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
def predict(rows,model,cuts):
 out=[]
 for r in rows:
  p={}
  for v in VIEWS:
   obs,pr=m8.probs(r,v,{'linear':model});p[v]=m8.reconstruct(obs,pr.get('linear',[]),'linear',cuts,True)
  p['m9']=p['contrast'] if m9.confidence(p['contrast'])>m9.confidence(p['sparse']) else p['sparse'];out.append(p)
 return out
def choose(p,policy):
 if ':' not in policy:return policy
 v,margin=policy.split(':');return v if m9.confidence(p[v])>m9.confidence(p['m9'])+float(margin) else 'm9'
def score(rows,preds):
 policies=['m9',*VIEWS]+[f'{v}:{t}' for v in ('projection','fusion') for t in (0,.05,.10,.20)]
 return {x:m8.metrics(rows,[p[choose(p,x)] for p in preds]) for x in policies}
def paired(rows,ps,policy):
 out={}
 for field in m8.FIELDS:
  res=reg=0
  for r,p in zip(rows,ps):
   g=C.Counter(x[field] for x in r['gold'] if x[field] is not None)
   prior=g&C.Counter(x['value'][field] for x in p['m9'] if x['value'][field] is not None)
   new=g&C.Counter(x['value'][field] for x in p[choose(p,policy)] if x['value'][field] is not None)
   res+=sum((new-prior).values());reg+=sum((prior-new).values())
  out[field]=dict(rescued=res,regressed=reg)
 return out
def bootstrap(rows,preds,policy):
 # Receipt-family bootstrap delta macro field F1 (equal one representative per component).
 def counts(r,p):
  out=[]
  for f in m8.FIELDS:
   g=C.Counter(x[f] for x in r['gold'] if x[f] is not None);z=C.Counter(x['value'][f] for x in p if x['value'][f] is not None)
   out.append([sum(g.values()),sum(z.values()),sum((g&z).values())])
  return out
 b=np.array([counts(r,p['m9']) for r,p in zip(rows,preds)])
 a=np.array([counts(r,p[choose(p,policy)]) for r,p in zip(rows,preds)])
 ix=np.random.default_rng(10).integers(0,len(rows),(1000,len(rows)))
 def f1(x):
  z=x[ix].sum(axis=1);return np.mean(2*z[:,:,2]/np.maximum(1,z[:,:,0]+z[:,:,1]),axis=1)
 d=f1(a)-f1(b);return [float(x) for x in np.quantile(d,[.025,.975])]
def run(old,new,prior,m9prior,private,tess):
 for k,sha in m6.TESS_SHA.items():assert m6.sha_file(tess/k)==sha
 parts,seal=freeze(old,new)
 assert seal['m8']==json.loads((prior/'seal.json').read_text())['selection']
 assert seal['m9']==json.loads((m9prior/'seal.json').read_text())['selection']
 private.mkdir(exist_ok=True);p=private/'seal.json'
 if p.exists():assert json.loads(p.read_text())==seal
 else:p.write_text(m6.canon(seal)+'\n')
 train=json.loads((prior/'train.json').read_text());assert m6.digest([r['key'] for r in train])==seal['m8']['train']
 model=m8.fit(train,'linear');cuts=json.loads((prior/'policy.json').read_text())['chosen']['field_specific'][2]
 assert json.loads((m9prior/'policy.json').read_text())['champion']=='contrast:0'
 dev=cache(parts['dev'],new,tess,private/'dev.json');dp=predict(dev,model,cuts);ds=score(dev,dp)
 candidate=max(ds,key=lambda x:(ds[x]['macro_f1'],ds[x]['tuple_metrics']['full_tuple_f1'],x=='m9',x))
 policy=dict(champion=candidate,cuts=cuts,dev_scores=ds)
 p=private/'policy.json'
 if p.exists():assert json.loads(p.read_text())==policy
 else:p.write_text(m6.canon(policy)+'\n')
 print('frozen',candidate,file=sys.stderr,flush=True)
 test=cache(parts['test'],new,tess,private/'test.json');tp=predict(test,model,cuts);ts=score(test,tp)
 res=dict(seal=seal,policy=policy,test=ts,paired={v:paired(test,tp,v) for v in ('projection','fusion',candidate)},
  delta_bootstrap95=bootstrap(test,tp,candidate),
  reach={'+'.join(v):m8.reach(test,v) for v in [('block','sparse','contrast'),('block','sparse','contrast','projection'),VIEWS]},
  seconds={v:statistics.mean(r['views'][v]['seconds'] for r in test) for v in VIEWS},
  acquisition={k:sum(r['acquisition'][k] for r in test) for k in ('proposed','crops','missing_observed','replaced','complement_tokens','nonempty_crops','crop_failures','seg_seconds')},
  selected=C.Counter(choose(p,candidate) for p in tp),
  record_gate={str(t):m8.metrics(test,[pr if m9.confidence(pr)>=t else [] for pr in [p[choose(p,candidate)] for p in tp]])['record'] for t in (.0,.4,.6,.8,.95)},failed_views=sum(r['views'][v]['failed'] for r in test for v in VIEWS))
 return res
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
