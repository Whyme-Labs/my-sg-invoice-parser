"""Distinct numeric evidence accounting and fixed observed-row operand programs."""
import csv, collections as C, itertools, json, math, sys, time, statistics, zipfile
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import m12
from m12 import m6,m8,val,geometry,SUMMARY,CONTACT,HANGUL,SHA,SEED,dhash,derived_name,korie_crop
FIELDS=('qty','unit','price')
def boxes(view):
    out=[]
    for t in view['words']:
        v=val(t['text'],'price')
        x0,y0,x1,y1=(t[k] for k in ('x1','y1','x2','y2'))
        if v is not None and x1>x0 and y1>y0:
            out.append(((x0,y0,x1,y1),{v}))
    return out
def overlap(a,b):
    i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
    # Conservative capacity: joined/split or overlapping readings share one occurrence.
    return i>=.5*min(aa,bb)
def physical(views):
    assert len({tuple(v['size']) for v in views})==1
    obs=[z for view in views for z in boxes(view)]
    parent=list(range(len(obs)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,(b,_) in enumerate(obs):
        for j in range(i):
            if overlap(b,obs[j][0]):parent[root(i)]=root(j)
    groups=C.defaultdict(set)
    for i,(_,alts) in enumerate(obs):groups[root(i)].update(alts)
    return list(groups.values())
def match(slots,groups):
    # Maximum cardinality matching; slots distinguished by item index and field,
    # even equal unit and line total or repeated quantity. One cluster has unit capacity.
    edge=[[i for i,g in enumerate(groups) if v in g] for _,_,v in slots]
    occupied={}
    def dfs(u,seen):
        for i in edge[u]:
            if i in seen:continue
            seen.add(i)
            if i not in occupied or dfs(occupied[i],seen):occupied[i]=u;return True
        return False
    for u in range(len(slots)):dfs(u,set())
    return len(occupied)
def slots(r):return [(i,f,g[f]) for i,g in enumerate(r['gold']) for f in FIELDS if g[f] is not None]
def reach(rows):
    variants={'eng:block': [('eng','block')], 'eng:sparse':[('eng','sparse')], 'kor+eng:block':[('kor+eng','block')], 'kor+eng:sparse':[('kor+eng','sparse')],
        'eng:union':[('eng','block'),('eng','sparse')], 'kor+eng:union':[('kor+eng','block'),('kor+eng','sparse')],
        'all:union':list(itertools.product(('eng','kor+eng'),('block','sparse')))}
    result={}
    for k,seq in variants.items():
        c=C.Counter()
        for r in rows:
            s=slots(r);views=[r['views'][a][b] for a,b in seq]
            raw=[v for view in views for _,v in boxes(view)];p=physical(views)
            av=set().union(*raw) if raw else set()
            c['gold']+=len(s);c['literal_membership']+=sum(x[2] in av for x in s)
            c['distinct_unmerged']+=match(s,raw);c['physical_clusters']+=len(p);c['raw_boxes']+=len(raw)
            c['distinct_physical']+=match(s,p)
            c['all_gold_distinct_somewhere']+=bool(s) and match(s,p)==len(s)
        result[k]=dict(c)
    return result
def row_program(view,order='qup',consensus=False):
    # Fixed hypotheses, no label-guided Korean training. Every returned value
    # must come from a separate token in a text-anchored observed row.
    w,h=view['size'];items=[]
    for row in geometry(view['words']):
        txt=' '.join(t[0] for t in row)
        if SUMMARY.search(txt) or m8.SUMMARY.search(txt):continue
        n=[(i,t,val(t[0],'price')) for i,t in enumerate(row) if val(t[0],'price') is not None]
        if len(n)<3:continue
        cand=[]
        for a,b,c in itertools.combinations(n,3):
            if not any(any(ch.isalpha() for ch in t[0]) for t in row[:a[0]]):continue
            q,u=(a,b) if order=='qup' else (b,a)
            qty=val(q[1][0],'qty');unit=u[2];price=c[2]
            if not qty or not unit or not price:continue
            if abs(qty*unit-price*100)>100:continue # within 0.01 displayed unit; all printed
            # Three tokens with separate physical positions
            if any(overlap(x[1][1:],y[1][1:]) for x,y in itertools.combinations((a,b,c),2)):continue
            span=(c[1][3]-a[1][1])/max(1,w)
            # Right edge proximity and compact row triple, deterministic tie break
            positions=tuple(x[1][3]/w for x in (q,u,c))
            score=positions[-1]-.15*span
            name=m8.name(' '.join(t[0] for t in row[:a[0]]))
            cand.append((score,positions,dict(name=name,qty=qty,unit=unit,price=price)))
        if cand:items.append(cand)
    # Repeated right-column alignments, not gold row IDs.
    out=[]
    for row in items:
        def rank(t):
            score,pos,_=t
            support=sum(any(max(abs(a-b) for a,b in zip(pos,v[1]))<=.04 for v in rr) for rr in items if rr is not row)
            return (support if consensus else 0,score)
        best=max(row,key=rank)
        if consensus and len(items)>1 and rank(best)[0]==0:continue
        out.append(dict(value=best[2],confidence={}))
    return out
def diagnostic(prior=Path('receipt-m12-private')):
    old=json.loads((prior/'observations.json').read_text())
    rows=[r for r in old if not r['quarantine']]
    return dict(scored=len(rows),reach=reach(rows))

def freeze_remaining(folder,m10,prior,private):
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
 p=prior/'seal.json'
 assert p.exists() and json.loads(p.read_text())==seal
 chosen=reps[36:]
 newseal=dict(prior_selection=seal['selection'],source_sha=SHA,selected=len(chosen),selection=m6.digest([r['key'] for r in chosen]),labels=m6.digest([r['gold'] for r in chosen]),remaining=0)
 q=private/'seal.json'
 if q.exists():assert json.loads(q.read_text())==newseal
 else:q.write_text(m6.canon(newseal)+'\n')
 return chosen,newseal

def acquire(folder,selected,tess,private):
    p=private/'observations.json'
    out=json.loads(p.read_text()) if p.exists() else []
    assert [r['key'] for r in out]==[m6.H(r['key']) for r in selected[:len(out)]]
    assert [r['gold'] for r in out]==[r['gold'] for r in selected[:len(out)]]
    for f,sha in m12.TESS.items():assert m6.sha_file(tess/f)==sha
    with zipfile.ZipFile(folder/'detection-test.zip') as z:
        for r in selected[len(out):]:
            with Image.open(BytesIO(z.read(r['path']))) as im:
                base=m6.base_image(im);views={}
                for lang in ('eng','kor+eng'):
                    views[lang]={}
                    for mode,psm in [('block',6),('sparse',11)]:
                        words,bad,sec=m6.ocr(base,psm,lang,tess)
                        views[lang][mode]=dict(words=words,size=base.size,failed=bad,seconds=sec)
            quarantine=any(CONTACT.search(' '.join(t['text'] for t in v['words'])) for vv in views.values() for v in vv.values())
            out.append(dict(key=m6.H(r['key']),gold=r['gold'],derived=r['derived'],views=views,quarantine=quarantine))
            tmp=p.with_suffix('.tmp');tmp.write_text(m6.canon(out)+'\n');tmp.replace(p)
            print('observed',len(out),'/',len(selected),file=sys.stderr,flush=True)
    return out
def evaluate(rows,m8p):
    tr=json.loads((m8p/'train.json').read_text());assert m6.digest([r['key'] for r in tr])==json.loads((m8p/'seal.json').read_text())['selection']['train']
    model=m8.fit(tr,'linear');cuts=json.loads((m8p/'policy.json').read_text())['chosen']['field_specific'][2]
    results={};preds={}
    for lang in ('eng','kor+eng'):
        for mode in ('block','sparse'):
            pp=[]
            for r in rows:
                obs,probs=m8.probs(dict(views=r['views'][lang]),mode,{'linear':model})
                pp.append(m8.reconstruct(obs,probs.get('linear',[]),'linear',cuts,True))
            preds[lang+':'+mode+':m8']=pp
            for order,cons in itertools.product(('qup','uqp'),(False,True)):
                k=lang+':'+mode+':'+order+(':consensus' if cons else '')
                preds[k]=[row_program(r['views'][lang][mode],order,cons) for r in rows]
            preds[lang+':'+mode+':m12hand']=[m12.korean_hand(r['views'][lang][mode]) for r in rows]
    for k,pp in preds.items():
        results[k]=dict(numeric=m8.metrics(rows,pp,FIELDS),raw=m8.metrics(rows,pp))
    # Predeclared primary comparison: Korean block qty-unit-price consensus vs M8 Korean block.
    def counts(r,p):
        return [[sum(g.values()),sum(z.values()),sum((g&z).values())] for f in FIELDS
            for g,z in [(C.Counter(x[f] for x in r['gold'] if x[f] is not None),C.Counter(x['value'][f] for x in p if x['value'][f] is not None))]]
    a=np.asarray([counts(r,p) for r,p in zip(rows,preds['kor+eng:block:m8'])])
    b=np.asarray([counts(r,p) for r,p in zip(rows,preds['kor+eng:block:qup:consensus'])])
    ix=np.random.default_rng(13).integers(0,len(rows),(1000,len(rows)))
    def mf(x):
        s=x[ix].sum(axis=1);return np.mean(2*s[:,:,2]/np.maximum(1,s[:,:,0]+s[:,:,1]),axis=1)
    return dict(variants=results,primary_delta95=np.quantile(mf(b)-mf(a),[.025,.975]).tolist())
def run(folder,m10,prior,m8p,tess,private):
    selected,seal=freeze_remaining(folder,m10,prior,private)
    allrows=acquire(folder,selected,tess,private);rows=[r for r in allrows if not r['quarantine']]
    assert rows
    return dict(seal=seal,dev_diagnostic=diagnostic(prior),held=dict(selected=len(allrows),scored=len(rows),quarantined=len(allrows)-len(rows),scored_selection=m6.digest([r['key'] for r in rows]),reach=reach(rows),
        ocr_seconds={l:statistics.mean(sum(v['seconds'] for v in r['views'][l].values()) for r in allrows) for l in ('eng','kor+eng')},
        failed=sum(v['failed'] for r in allrows for vv in r['views'].values() for v in vv.values()),**evaluate(rows,m8p)))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
