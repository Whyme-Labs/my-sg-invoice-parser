"""Template-disjoint synthetic invoice OCR transfer. No private data or financial authority."""
from pathlib import Path
from io import BytesIO
from decimal import Decimal
import collections as C, hashlib, itertools, json, math, re, statistics, subprocess, sys, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from scipy.stats import beta
import benchmark as b
import sroie as s
from receipt import amount,candidates,features,geometry,baseline,norm
from m3 import repairs

PIN='6dbea252c59b06c0b9fa3f19391e7bac0ab7a482'
SHA={'train':'26672c2216cbb9821b391798301bceeeaa3cc570d5ebb1f195f98e602647cd83','test':'eb94671386e613fb812ef7e146b8eec0cef7ea3e14c1b2d041f84d59f30a4954'}
F=('total_price','subtotal_price','tax_price')
SEED='receipt-m5-layout-transfer-2027-01-01'
PATH=re.compile(r'Template(\d+)_Instance(\d+)\.jpg')
CURRENCY=r'(?:rs\.?|inr|usd|eur|gbp|myr|rm|sgd|s\$|idr|rp\.?|aed|aud|cad|jpy|\$|€|£|₹|¥)'
CUE={
 'total_price':re.compile(r'(?i)\b(?:grand\s+total|total\s+amount|total)\b'),
 'subtotal_price':re.compile(r'(?i)\bsub\s*[- ]?\s*total\b'),
 'tax_price':re.compile(r'(?i)\b(?:tax|vat|gst|cgst|sgst|igst)\b'),
}
EXCLUDE_TOTAL=re.compile(r'(?i)\b(?:sub\s*[- ]?\s*total|total\s+(?:in\s+)?words|total\s+tax|tax\s+total|discount|amount\s+due|balance\s+due)\b')
def H(x):return hashlib.sha256(str(x).encode()).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x):return H(canon(x))
def money(txt):
    """Normalize explicit currency affixes and valid Indian/western grouping; no added digits."""
    t=norm(txt).strip()
    if not t or '%' in t or '/' in t or ':' in t:return None
    t=re.sub(r'^'+CURRENCY+r'\s*','',t,flags=re.I)
    t=re.sub(r'\s*'+CURRENCY+r'$','',t,flags=re.I).strip()
    neg=False
    if t.startswith('(') and t.endswith(')'):t=t[1:-1].strip();neg=True
    if t.startswith('-'):t=t[1:];neg=True
    if ' ' in t:return None
    if re.fullmatch(r'\d{1,3}(?:,\d{2})+,\d{3}(?:\.\d{2})?',t):
        v=int(Decimal(t.replace(',',''))*100)
    else:
        v=amount(t)
        if v is None or v<0:return None
    return -v if neg else v

def money_text(n):
    return ('-' if n<0 else '')+str(abs(n)//100)+'.'+str(abs(n)%100).zfill(2)

def region_value(tokens):
    # Only a single explicit monetary value; do not choose a number from a rate card.
    vals=set()
    for i,t in enumerate(tokens):
        if i+1<len(tokens) and tokens[i+1]=='%':continue
        n=money(t)
        if n is not None:vals.add(n)
    if len(vals)==1:return next(iter(vals))
    return None

def gold(row):
    by=C.defaultdict(list)
    for t,box,word in zip(row['ner_tags'],row['bboxes'],row['tokens']):
        by[(t,tuple(box))].append(word)
    labels={f:set() for f in F};ambiguous=set();tagged_total=0
    for (tag,box),words in by.items():
        txt=' '.join(words);v=region_value(words)
        if tag==1:
            tagged_total+=1
            if v is None:ambiguous.add('total_price')
            else:labels['total_price'].add(v)
        # The mirror collapses other money fields into an other tag; use only explicit,
        # unambiguous same-region label + one value, not an inferred annotation class.
        for f in F[1:]:
            if not CUE[f].search(txt) or CUE['total_price'].search(txt) and f=='tax_price':continue
            if f=='subtotal_price' and CUE['tax_price'].search(txt):continue
            if re.search(r'(?i)\b(?:discount|amount\s+due|balance\s+due|rate\s+card)\b',txt):continue
            if v is not None:labels[f].add(v)
            else:ambiguous.add(f)
    return {f:next(iter(v)) if len(v)==1 and f not in ambiguous else None for f,v in labels.items()},tagged_total

def scan(folder):
    # Source path retains exact publisher template / instance filenames, unlike numeric id reset per split.
    groups=C.defaultdict(list)
    for split,expected in SHA.items():
        file=folder/(split+'.parquet');assert s.sha_file(file)==expected
        offset=0
        for bch in pq.ParquetFile(file).iter_batches(columns=['image'],batch_size=16):
            for i,row in enumerate(bch.to_pylist()):
                m=PATH.fullmatch(row['image']['path'] or '');assert m is not None
                t,j=map(int,m.groups());groups[t].append((split,offset+i,j))
            offset+=bch.num_rows
    assert len(groups)==50 and all(len(x)==200 and len({v[2] for v in x})==200 and len({v[0] for v in x})==1 for x in groups.values())
    tr=sorted([k for k,v in groups.items() if v[0][0]=='train'],key=lambda t:H(SEED+'template'+str(t)))
    official=sorted(set(groups)-set(tr),key=lambda t:H(SEED+'template'+str(t)))
    assert len(tr)==43 and len(official)==7
    dev=tr[:12];held=tr[12:]+official
    def choose(templates,dev=False):
        out=[]
        for t in templates:
            pool=groups[t]
            # Exact first three test rows looked at in a preliminary schema inspection:
            # exclude those instances, plus first three train rows of Template12 likewise.
            pool=[v for v in pool if not(t in (10,12) and v[2] in (0,1,10))]
            selected=sorted(pool,key=lambda q:H(SEED+str(t)+':'+str(q[2])))[:2 if dev or t in official else 1]
            for sp,i,j in selected:out.append((sp,i,t,j))
        return out
    plan={'dev':choose(dev,True),'held':choose(held)}
    assert len(plan['dev'])==24 and len(plan['held'])==45 and not {x[2] for x in plan['dev']}&{x[2] for x in plan['held']}
    seal=dict(source_pin=PIN,source_sha=SHA,seed=SEED,source_templates=50,source_instances_per_template=200,
              split_templates={'train':43,'test':7},sample_templates={'dev':12,'held':38,'official_test':7},
              sample_rows={k:len(v) for k,v in plan.items()},selection_hash={k:digest(v) for k,v in plan.items()})
    return plan,seal
def load_selected(folder,plan):
    idx={(sp,i):(t,j,group) for group,rows in plan.items() for sp,i,t,j in rows};out={}
    for split in SHA:
        offset=0
        for batch in pq.ParquetFile(folder/(split+'.parquet')).iter_batches(batch_size=16):
            for i,r in enumerate(batch.to_pylist()):
                k=(split,offset+i)
                if k not in idx:continue
                t,j,group=idx[k]
                assert tuple(map(int, PATH.fullmatch(r['image']['path']).groups()))==(t,j)
                assert len(r['tokens'])==len(r['ner_tags'])==len(r['bboxes'])
                target,tagged=gold(r)
                out[(split,offset+i,t,j)]=dict(image=r['image']['bytes'],target=target,tagged=tagged,official=split=='test',
                     key=H(SEED+str(t)+':'+str(j)),family=H(SEED+'template'+str(t)),group=group)
            offset+=batch.num_rows
    return {k:[out[x] for x in rows] for k,rows in plan.items()}

def extended_candidates(words,size):
    """Bounded same-line explicit currency/grouping normalization and observed punctuation joins."""
    rows=geometry(words);out=[];seen=set()
    def emit(row,i,j,n,st):
        val=money(st)
        if val is None:return
        comp=row[j:j+n]
        x1=min(t[1] for t in comp);y1=min(t[2] for t in comp);x2=max(t[3] for t in comp);y2=max(t[4] for t in comp)
        key=(val,x1,y1,x2,y2)
        if key in seen:return
        seen.add(key)
        raw=[dict(text=t[0],x1=t[1],y1=t[2],x2=t[3],y2=t[4]) for ii,rr in enumerate(rows) for jj,t in enumerate(rr) if not(ii==i and j<=jj<j+n)]
        raw.append(dict(text=money_text(val),x1=x1,y1=y1,x2=x2,y2=y2));cs=candidates(raw,size)
        hit=[c for c in cs if c['box']==(x1,y1,x2,y2) and c['value']==val]
        if hit:out.append((hit[0],cs,tuple((t[1],t[2],t[3],t[4]) for t in comp)))
    for i,row in enumerate(rows):
        for j,t in enumerate(row):
            # Only new single-token values or new explicit formatting.
            v=money(t[0])
            if v is not None and v!=amount(t[0]):emit(row,i,j,1,t[0])
            for n in (2,3):
                part=row[j:j+n]
                if len(part)!=n:continue
                if any(q[1]-p[3] > .65*max(1,p[4]-p[2],q[4]-q[2]) or abs((p[2]+p[4]-q[2]-q[4])/2)>.5*max(1,p[4]-p[2],q[4]-q[2]) for p,q in zip(part,part[1:])):continue
                # Explicit separator at a fragment boundary, or recognized currency affix.
                if not(any(re.search(r'[,.]$',p[0]) or re.match(r'^[,.]',q[0]) for p,q in zip(part,part[1:])) or
                       any(re.fullmatch(CURRENCY,x[0],re.I) for x in (part[0],part[-1]))):continue
                st=''.join(t[0] for t in part)
                emit(row,i,j,n,st)
            if len(out)>=64:return out[:64]
    return out[:64]
def score(cs,models):
    out={f:{} for f in F}
    if not cs:return out
    X=[features(c,cs,True) for c in cs]
    for f,(vec,clf,*_) in models.items():
        for c,p in zip(cs,clf.predict_proba(vec.transform(X))[:,1]):
            k=str(c['value']);out[f][k]=max(out[f].get(k,0),float(p))
    return out
def score_extra(items,models):
    out={f:{} for f in F}
    if not items:return out
    X=[features(c,ctx,True) for c,ctx,_ in items]
    for f,(vec,clf,*_) in models.items():
        for (c,ctx,parts),p in zip(items,clf.predict_proba(vec.transform(X))[:,1]):
            k=str(c['value']);out[f][k]=max(out[f].get(k,0),float(p))
    return out
def merge_scores(*heads):
    out={f:{} for f in F}
    for h in heads:
        for f in F:
            for n,p in h[f].items():out[f][n]=max(out[f].get(n,0.),p)
    return out
def prepare_view(words,size,models):
    cs=candidates(words,size);raw=score(cs,models)
    ext=score_extra(extended_candidates(words,size),models)
    old=score_extra([(v['candidate'],v['context'],v['parts']) for v in repairs(words,size)],models)
    return dict(raw=raw,extended=merge_scores(raw,ext,old),hand={f:baseline(cs,f) for f in F})
def ocr(im,psm):
    try:return s.ocr(im,psm),False
    except (subprocess.SubprocessError,ValueError):return [],True
def scale(im,ratio):
    return im.resize((max(1,round(im.width*ratio)),max(1,round(im.height*ratio))),Image.Resampling.LANCZOS)
def crop_boxes(words,size):
    options=[];w,h=size
    for row in geometry(words):
        txt=' '.join(x[0] for x in row)
        field=None
        if CUE['subtotal_price'].search(txt):field='subtotal_price'
        elif CUE['total_price'].search(txt) and not EXCLUDE_TOTAL.search(txt):field='total_price'
        elif CUE['tax_price'].search(txt):field='tax_price'
        if not field:continue
        lo=min(x[2] for x in row);hi=max(x[4] for x in row);ht=max(1,hi-lo)
        if ht>h*.1:continue
        box=(0,max(0,int(lo-.5*ht)),w,min(h,int(hi+.5*ht)+1))
        if box[3]>box[1]:options.append((field,box))
    out=[]
    for f in F:
        for field,box in reversed(options):
            if field==f and all(min(box[3],o[3])<=max(box[1],o[1]) for o in out):
                out.append(box);break
        if len(out)>=2:break
    return out
def observe(im,models):
    start=time.perf_counter();w,fail=ocr(im,6);p=prepare_view(w,im.size,models);p.update(seconds=time.perf_counter()-start,failed=int(fail),calls=1)
    views={'primary':p}
    for name,psm,up in [('sparse',11,1),('upscale',6,2)]:
        start=time.perf_counter();img=im if up==1 else scale(ImageOps.autocontrast(ImageOps.grayscale(im),cutoff=1),up)
        z,bad=ocr(img,psm);v=prepare_view(z,img.size,models);v.update(seconds=time.perf_counter()-start,failed=int(bad),calls=1);views[name]=v
    start=time.perf_counter();crops=[];failures=0
    for box in crop_boxes(w,im.size):
        img=scale(ImageOps.autocontrast(ImageOps.grayscale(im.crop(box)),cutoff=1),2)
        z,bad=ocr(img,7);failures+=bad
        # Preserve original page-relative geometry. Crop observations only; no copied primary words.
        for q in z:
            q['x1']/=2;q['x2']/=2;q['y1']=q['y1']/2+box[1];q['y2']=q['y2']/2+box[1]
        crops.append(prepare_view(z,im.size,models))
    views['crop']=dict(raw=merge_scores(*(x['raw'] for x in crops)),extended=merge_scores(*(x['extended'] for x in crops)),
      hand={f:None for f in F},seconds=time.perf_counter()-start,failed=failures,calls=len(crops))
    return views

def top(v):return sorted(v,key=lambda n:(-v[n],int(n)))
def predict(row,policy):
    mode,cutoff,bonus,ext=policy
    p=row['views']['primary'];v=p['extended' if ext else 'raw']['total_price'];r=top(v);conf=v[r[0]] if r else 0.;margin=conf-v[r[1]] if len(r)>1 else conf
    names=['primary']
    if mode in ('sparse','upscale','crop'):names.append(mode)
    elif mode.startswith('adaptive_') and margin<cutoff:names.append(mode.split('_')[1])
    field={}
    for f in F:
        allv=C.defaultdict(list)
        for n in names:
            for value,score in row['views'][n]['extended' if ext else 'raw'][f].items():allv[value].append(score)
        val={n:min(1.,max(a)+bonus*(len(a)-1)) for n,a in allv.items()}
        ranked=top(val)
        field[f]=dict(best=(int(ranked[0]),val[ranked[0]]) if ranked else (None,0.),reachable=list(val))
    if mode=='hand':field={f:dict(best=(p['hand'][f],1.),reachable=field[f]['reachable']) for f in F}
    return field,names
def metric(rows,pred,cuts):
    c={f:C.Counter() for f in F};r=C.Counter();times=[]
    for row,(field,names) in zip(rows,pred):
        label=row['target'];allright=True;presentright=True
        for f in F:
            a=c[f];v,p=field[f]['best'];v=v if p>=cuts[f] else None;g=label[f]
            a['present']+=g is not None;a['reachable']+=g is not None and str(g) in field[f]['reachable'];a['accepted']+=v is not None;a['correct']+=v is not None and v==g
            a['wrong_present']+=v is not None and g is not None and v!=g;a['unlabeled_output']+=v is not None and g is None;a['missing_present']+=v is None and g is not None
            allright&=v==g;presentright&=g is None or v==g
        r['record_exact']+=allright;r['present_record_exact']+=presentright
        r['calls']+=sum(row['views'][n]['calls'] for n in names);r['failed']+=sum(row['views'][n]['failed'] for n in names)
        times.append(sum(row['views'][n]['seconds'] for n in names))
    metrics={f:dict(a,f1=2*a['correct']/max(1,a['present']+a['accepted']),precision=a['correct']/max(1,a['accepted']),recall=a['correct']/max(1,a['present']),
         accepted_error_upper95=float(beta.ppf(.95,a['accepted']-a['correct']+1,a['correct'])) if a['correct'] else 1.) for f,a in c.items()}
    return dict(r,n=len(rows),fields=metrics,macro_f1=float(np.mean([a['f1'] for a in metrics.values()])),mean_seconds=statistics.mean(times),p95_seconds=float(np.quantile(times,.95)),mean_calls=r['calls']/len(rows))
def tune(dev,p):
    pred=[predict(r,p) for r in dev]
    # Tune field thresholds separately using dev only.
    cuts={}
    for f in F:
        def criterion(t):
            m=metric(dev,pred,{k:(t if k==f else 1.) for k in F})['fields'][f]
            return (m['f1'],t)
        cuts[f]=.5 if p[0]=='hand' else max((0.,.4,.5,.6,.7,.8,.9,.95,.98),key=criterion)
    return cuts,metric(dev,pred,cuts)
def calibrate(dev):
    scored=[]
    for mode,cutoffs in [('hand',(0.,)),('single',(0.,)),('sparse',(0.,)),('upscale',(0.,)),('crop',(0.,)),('adaptive_sparse',(.05,.15,.3)),('adaptive_upscale',(.05,.15,.3)),('adaptive_crop',(.05,.15,.3))]:
        for cutoff,bonus,ext in itertools.product(cutoffs,(0.,.05) if mode not in ('hand','single') else (0.,),(False,True) if mode=='single' else (mode!='hand',)):
            p=(mode,cutoff,bonus,ext);cuts,m=tune(dev,p);scored.append((p,cuts,m))
    def select(fn):
        return max((x for x in scored if fn(x[0],x[2])),key=lambda x:(x[2]['fields']['total_price']['f1'],x[2]['macro_f1'],-x[2]['calls'],str(x[0])))
    return {'hand':select(lambda p,m:p[0]=='hand'),'raw':select(lambda p,m:p[0]=='single' and not p[3]),
       'extended':select(lambda p,m:p[0]=='single' and p[3]),
       **{v:select(lambda p,m,pv=v:p[0]==pv) for v in ('sparse','upscale','crop')},
       'adaptive':select(lambda p,m:p[0].startswith('adaptive_') and m['mean_calls']<=1.7)}
def report(cache):
    dev,held=cache['dev'],cache['held'];chosen=calibrate(dev);official=[r for r in held if r['official']]
    return dict(seal=cache['seal'],variants={k:dict(policy=p,cuts=cuts,dev=m,held=metric(held,[predict(r,p) for r in held],cuts),
        official=metric(official,[predict(r,p) for r in official],cuts)) for k,(p,cuts,m) in chosen.items()},
        source_label_present={k:{f:sum(r['target'][f] is not None for r in v) for f in F} for k,v in [('dev',dev),('held',held),('official',official)]},
        tag1_regions={k:sum(r['tagged'] for r in v) for k,v in [('dev',dev),('held',held),('official',official)]})
def main(data,cord,private,mode):
    private.mkdir(parents=True,exist_ok=True);file=private/'private-cache.json'
    if mode=='replay':cache=json.loads(file.read_text())
    elif mode=='collect':
        plan,seal=scan(data);selected=load_selected(data,plan)
        seal['label_hash']={k:digest([r['target'] for r in v]) for k,v in selected.items()}
        (private/'seal.json').write_text(canon(seal)+'\n')
        rows,_=b.data(cord);models={f:b.fit(rows['train'],True,f) for f in F}
        cache=dict(seal=seal)
        for split in ('dev','held'):
            rr=[]
            for i,r in enumerate(selected[split]):
                with Image.open(BytesIO(r['image'])) as img:
                    v=observe(img.convert('RGB'),models)
                rr.append({k:r[k] for k in ('key','family','target','official','tagged')}|{'views':v})
                if (i+1)%6==0:print(split,i+1,'/',len(selected[split]),file=sys.stderr,flush=True)
            cache[split]=rr
            if split=='dev':
                chosen=calibrate(rr);(private/'frozen-policy.json').write_text(canon({k:[p,c] for k,(p,c,m) in chosen.items()})+'\n')
        file.write_text(canon(cache)+'\n')
    else:raise ValueError(mode)
    print(json.dumps(report(cache),sort_keys=True,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
