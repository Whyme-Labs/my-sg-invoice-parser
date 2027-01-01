"""CORD-v2 paired multi-field OCR transfer. Local research, not financial authority."""
import sys,json,hashlib,collections as C,statistics,time,subprocess,itertools
from pathlib import Path
from io import BytesIO
import numpy as np
import pyarrow.parquet as pq
from PIL import Image,ImageOps
from scipy.stats import beta
import benchmark as b
import sroie as s
from receipt import candidates,baseline,features,FIELDS

VIEWS=('reference','psm6','contrast4')
N={'validation':32,'test':48}
CUTS=(0.,.4,.5,.6,.7,.8,.9,.95,.98)
SEED='receipt-m4-freeze-2027-01-01'
def H(x):return hashlib.sha256(str(x).encode()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x):return H(canonical(x))
def load(path):
    rows=[];files={}
    for split,sha in b.SHA.items():
        file=next(path.glob(split+'*.parquet'));assert s.sha_file(file)==sha
        files[split]=file
        for i,x in enumerate(pq.read_table(file,columns=['ground_truth']).to_pylist()):
            g=json.loads(x['ground_truth']);r=b.extract(g,split)
            r['index']=i;r['key']=H(split+':'+str(i)+':'+r['sig'])
            r['size']=[g['meta']['image_size'][k] for k in ('width','height')]
            rows.append(r)
    cross=set()
    for key in ('sig','template'):
        groups=C.defaultdict(list)
        for i,r in enumerate(rows):groups[r[key]].append(i)
        for ids in groups.values():
            if len({rows[i]['split'] for i in ids})>1:cross.update(ids)
    splits={k:[r for i,r in enumerate(rows) if r['split']==k and i not in cross] for k in files}
    assert {k:len(v) for k,v in splits.items()}=={'train':195,'validation':96,'test':95}
    sample={}
    for split,n in N.items():
        pool=sorted(splits[split],key=lambda x:H(SEED+x['key']));selected=[];seen=set()
        for r in pool:
            if r['template'] in seen:continue
            seen.add(r['template']);selected.append(r)
            if len(selected)==n:break
        assert len(selected)==n
        sample[split]=selected
    seal=dict(seed=SEED,source_pin='7f0115a4b758a71d6473b8d085751692da2fef98',hashes=b.SHA,
              rows={k:len(v) for k,v in splits.items()},quarantined=len(cross),
              selected={k:digest([r['key'] for r in v]) for k,v in sample.items()},
              labels={k:digest([r['target'] for r in v]) for k,v in sample.items()})
    return splits,sample,files,seal

def score_candidates(cs,models):
    out={}
    feat=[features(c,cs,True) for c in cs]
    for field,m in models.items():
        if not cs:out[field]={};continue
        vec,clf,*_=m
        scores=clf.predict_proba(vec.transform(feat))[:,1];v={}
        for c,p in zip(cs,scores):
            key=str(c['value']);v[key]=max(v.get(key,0.),float(p))
        out[field]=v
    return out
def view(cs,models,seconds=0.,failed=False):
    return dict(fields=score_candidates(cs,models),baseline={f:baseline(cs,f) for f in FIELDS},
                seconds=seconds,failed=failed)
def observe(im,name,models):
    if name=='contrast4':
        img=ImageOps.autocontrast(ImageOps.grayscale(im),cutoff=1)
        w=min(1200,max(800,img.width));img=img.resize((w,max(1,round(img.height*w/img.width))),Image.Resampling.LANCZOS);psm=4
    else:img=im;psm=6
    start=time.perf_counter();failed=False
    try:words=s.ocr(img,psm)
    except (subprocess.SubprocessError,ValueError):words=[];failed=True
    out=view(candidates(words,img.size),models,failed=failed)
    out['seconds']=time.perf_counter()-start
    return out
def collect(files,rows,models,split):
    selected={r['index']:r for r in rows};out={};offset=0
    for batch in pq.ParquetFile(files[split]).iter_batches(batch_size=4,columns=['image']):
        for i,x in enumerate(batch.to_pylist()):
            r=selected.get(offset+i)
            if not r:continue
            with Image.open(BytesIO(x['image']['bytes'])) as source:
                im=source.convert('RGB')
                # OCR uses true decoded image dimensions, not annotation box dimensions.
                record={"key":r['key'],"target":r['target'],"views":{"reference":view(r['cs'],models)}}
                for v in VIEWS[1:]:record['views'][v]=observe(im,v,models)
                out[r['key']]=record
            if len(out)%8==0:print(split,'observed',len(out),'/',len(rows),file=sys.stderr,flush=True)
        offset+=batch.num_rows
    assert len(out)==len(rows)
    return [out[r['key']] for r in rows]
def union_scores(record,views,consensus):
    out={}
    for f in FIELDS:
        vals=C.defaultdict(list)
        for v in views:
            for n,p in record['views'][v]['fields'][f].items():vals[n].append(p)
        out[f]={n:min(1.,max(ps)+consensus*(len(ps)-1)) for n,ps in vals.items()}
    return out
def top(scores,k=5):
    return sorted(scores,key=lambda n:(-scores[n],int(n)))[:k]
def arith(scores,bonus):
    """Re-rank only observed values. Never compute a missing field from another field.
    A hypothesis may gain at most one bonus; relation validity is not correctness."""
    if not bonus:return {f:dict(v) for f,v in scores.items()}
    out={f:dict(v) for f,v in scores.items()}
    for a,x,y in [('total_price','subtotal_price','tax_price'),('cashprice','total_price','changeprice')]:
        for i,j,k in itertools.product(top(scores[a],4),top(scores[x],4),top(scores[y],4)):
            if int(i)!=int(j)+int(k) or min(int(j),int(k))<=0:continue
            strength=min(scores[a][i],scores[x][j],scores[y][k])
            if strength<.45:continue
            for f,n in ((a,i),(x,j),(y,k)):
                out[f][n]=max(out[f][n],min(1.,scores[f][n]+bonus*strength))
    return out
def view_choice(record,mode,trigger):
    if mode=='reference':return ('reference',)
    if mode in ('single','handwritten'):return ('psm6',)
    if mode=='always':return ('psm6','contrast4')
    f=record['views']['psm6']['fields']['total_price'];v=top(f,2)
    conf=f[v[0]] if v else 0.
    margin=conf-f[v[1]] if len(v)>1 else conf
    if mode=='conf':ask=conf<trigger
    elif mode=='margin':ask=margin<trigger
    else:raise ValueError(mode)
    return ('psm6','contrast4') if ask else ('psm6',)
def predict(row,mode,trigger,consensus,bonus):
    vv=view_choice(row,mode,trigger)
    raw=union_scores(row,vv,consensus)
    if mode=='handwritten':
        return {f:(row['views'][vv[0]]['baseline'][f],1.) for f in FIELDS},raw,vv
    refined=arith(raw,bonus)
    result={}
    for f in FIELDS:
        best=top(refined[f],1)
        result[f]=(int(best[0]),refined[f][best[0]]) if best else (None,0.)
    return result,raw,vv
def threshold(p,c):return p[0] if p[1]>=c else None
def field_metrics(rows,preds,cut,f):
    c=C.Counter()
    for r,(pred,raw,vv) in zip(rows,preds):
        g=r['target'][f];p=threshold(pred[f],cut)
        c['present']+=g is not None;c['reachable']+=g is not None and str(g) in raw[f]
        c['accepted']+=p is not None;c['correct']+=p is not None and p==g
        c['wrong_present']+=p is not None and g is not None and p!=g
        c['output_without_label']+=p is not None and g is None
        c['missing_present']+=p is None and g is not None
    n=c['accepted'];err=n-c['correct']
    return dict(c,precision=c['correct']/max(1,n),recall=c['correct']/max(1,c['present']),
                f1=2*c['correct']/max(1,n+c['present']),
                error_upper95=float(beta.ppf(.95,err+1,n-err)) if err<n else 1.)
def tune_cuts(rows,preds):
    return {f:max(CUTS,key=lambda t:(field_metrics(rows,preds,t,f)['f1'],t)) for f in FIELDS}
def evaluate(rows,preds,cuts):
    fields={f:field_metrics(rows,preds,cuts[f],f) for f in FIELDS};c=C.Counter();secs=[]
    for r,(pred,raw,vv) in zip(rows,preds):
        p={f:threshold(pred[f],cuts[f]) for f in FIELDS}
        c['record_exact']+=p==r['target'];c['present_fields_exact']+=all(p[f]==r['target'][f] for f in FIELDS if r['target'][f] is not None)
        c['full_record_has_label']+=any(r['target'][f] is not None for f in FIELDS)
        c['records_with_wrong_present']+=any(p[f] is not None and r['target'][f] is not None and p[f]!=r['target'][f] for f in FIELDS)
        c['records_with_unlabeled_output']+=any(p[f] is not None and r['target'][f] is None for f in FIELDS)
        c['records_review_all']+=all(p[f] is None for f in FIELDS)
        c['calls']+=sum(v!='reference' for v in vv)
        c['failed_calls']+=sum(r['views'][v]['failed'] for v in vv)
        secs.append(sum(r['views'][v]['seconds'] for v in vv))
    present=sum(x['present'] for x in fields.values());accepted=sum(x['accepted'] for x in fields.values());correct=sum(x['correct'] for x in fields.values())
    return dict(c,n=len(rows),macro_f1=float(np.mean([v['f1'] for v in fields.values()])),
                micro_f1=2*correct/max(1,present+accepted),correct_fields=correct,accepted_fields=accepted,
                present_fields=present,reach=sum(x['reachable'] for x in fields.values()),
                mean_calls=c['calls']/len(rows),mean_seconds=statistics.mean(secs),p95_seconds=float(np.quantile(secs,.95)),fields=fields)
def run_pred(rows,p):return [predict(r,*p) for r in rows]
def calibrate(dev):
    policies=[('reference',0.,0.,0.),('handwritten',0.,0.,0.),('single',0.,0.,0.)]
    for mode,triggers in [('single',(0.,)),('always',(0.,)),('conf',(.6,.75,.85,.95)),('margin',(.05,.15,.3))]:
        for tr,co,ar in itertools.product(triggers,(0.,.05,.1) if mode!='single' else (0.,),(0.,.1,.2)):
            p=(mode,tr,co,ar)
            if p not in policies:policies.append(p)
    scored=[]
    for p in policies:
        pred=run_pred(dev,p);cuts={f:.5 for f in FIELDS} if p[0]=='handwritten' else tune_cuts(dev,pred)
        m=evaluate(dev,pred,cuts);scored.append((p,cuts,m))
    def select(fn):
        return max((v for v in scored if fn(v[0],v[2])),key=lambda v:(v[2]['macro_f1'],v[2]['micro_f1'],-v[2]['accepted_fields']+v[2]['correct_fields'],-v[2]['calls'],str(v[0])))
    exact=lambda mode:select(lambda p,m:p[0]==mode and p[2:]==(0.,0.))
    chosen=dict(reference=exact('reference'),handwritten=exact('handwritten'),single=exact('single'),
         single_arithmetic=select(lambda p,m:p[0]=='single' and p[3]>0),
         fixed_two=select(lambda p,m:p[0]=='always' and p[3]==0),
         fixed_two_arithmetic=select(lambda p,m:p[0]=='always' and p[3]>0),
         adaptive=select(lambda p,m:p[0] in ('conf','margin') and m['mean_calls']<=1.5))
    return chosen
def report(cache):
    dev,test=cache['dev'],cache['test'];chosen=calibrate(dev)
    return dict(seal=cache['seal'],notes='Reference held previously exposed; new OCR observations; not independent merchant/source holdout.',
        variants={name:dict(policy=p,cuts=cuts,dev=m,test=evaluate(test,run_pred(test,p),cuts),
                            fixed_cut_65_test=evaluate(test,run_pred(test,p),{f:.65 for f in FIELDS})) for name,(p,cuts,m) in chosen.items()})
def main(data,private,mode):
    private.mkdir(parents=True,exist_ok=True);cachefile=private/'private-cache.json'
    if mode=='replay':cache=json.loads(cachefile.read_text())
    elif mode=='collect':
        splits,sample,files,seal=load(data)
        (private/'seal.json').write_text(canonical(seal)+'\n')
        models={f:b.fit(splits['train'],True,f) for f in FIELDS}
        dev=collect(files,sample['validation'],models,'validation')
        # Development-only selection fixed and persisted before first test OCR.
        (private/'frozen-policy.json').write_text(canonical({k:(p,cuts) for k,(p,cuts,_) in calibrate(dev).items()})+'\n')
        test=collect(files,sample['test'],models,'test')
        cache=dict(seal=seal,dev=dev,test=test)
        cachefile.write_text(canonical(cache)+'\n')
    else:raise ValueError(mode)
    print(json.dumps(report(cache),sort_keys=True,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
