"""Fresh merchant-family SROIE OCR evaluation, offline. No raw receipts exported."""
from pathlib import Path
from io import BytesIO
import json,sys,time,subprocess,collections as C,itertools,statistics
import numpy as np
from PIL import Image,ImageOps
import pyarrow.parquet as pq
import sroie as s
import benchmark as b
from receipt import candidates,lexical,baseline
VIEWS=('psm6','psm11','contrast4')
def inputs(folder,rows):
    files=C.defaultdict(dict)
    for r in rows:files[r['split']][r['index']]=r
    out={}
    for split,idx in files.items():
        offset=0
        for batch in pq.ParquetFile(folder/(split+'.parquet')).iter_batches(batch_size=8,columns=['image']):
            for i,x in enumerate(batch.to_pylist()):
                if offset+i in idx:out[idx[offset+i]['key']]=x['image']['bytes']
            offset+=batch.num_rows
    assert len(out)==len(rows)
    return out
def observe(img,view,model):
    original=img.size
    if view=='contrast4':
        im=ImageOps.autocontrast(ImageOps.grayscale(img),cutoff=1)
        w=min(1200,max(800,im.width)); im=im.resize((w,max(1,round(im.height*w/im.width))),Image.Resampling.LANCZOS)
        psm=4
    else:im=img;psm=6 if view=='psm6' else 11
    start=time.perf_counter();failed=False
    try:words=s.ocr(im,psm)
    except (subprocess.SubprocessError,ValueError):words=[];failed=True
    cs=candidates(words,im.size);vec,clf,*_=model
    scores=clf.predict_proba(vec.transform([b.features(c,cs,True) for c in cs]))[:,1] if cs else []
    vals={}
    for c,p in zip(cs,scores):
        v=str(c['value']); old=vals.get(v,[0.,0])
        vals[v]=[max(old[0],float(p)),max(old[1],lexical(c,'total_price'))]
    ranked=sorted(vals,key=lambda v:(-vals[v][0],int(v)))
    return dict(vals=vals,top=ranked[0] if ranked else None,score=vals[ranked[0]][0] if ranked else 0.,
        margin=(vals[ranked[0]][0]-vals[ranked[1]][0]) if len(ranked)>1 else 0.,
        baseline=str(baseline(cs,'total_price')),words=len(words),ratio=original[1]/original[0],
        failed=failed,seconds=time.perf_counter()-start)
def collect(folder,rows,model):
    images=inputs(folder,rows);out=[]
    for i,r in enumerate(rows):
        with Image.open(BytesIO(images[r['key']])) as source:
            im=source.convert('RGB');assert im.size==tuple(r['size'])
            record=dict(key=s.H(r['key']),target=str(r['target']['total_price']),views={v:observe(im,v,model) for v in VIEWS})
            out.append(record)
        if (i+1)%8==0: print('observed',i+1,'/',len(rows),file=sys.stderr,flush=True)
    return out
def select(row,views,bonus=0.0,cut=0.0):
    vals=C.defaultdict(list)
    for v in views:
        for n,(p,cue) in row['views'][v]['vals'].items():vals[n].append((p,cue))
    if not vals:return None
    def score(n):
        entries=vals[n]
        return max(p for p,c in entries)+bonus*(len(entries)-1)
    best=min(vals,key=lambda n:(-score(n),int(n)))
    return best if score(best)>=cut else None
def acquire(row,policy):
    mode,view,threshold,bonus,cut=policy
    primary=row['views']['psm6']
    if mode=='single':return [view]
    if mode=='always':return ['psm6',view]
    if mode=='all':return list(VIEWS)
    if mode=='confidence':flag=primary['score']<threshold or primary['top'] is None
    elif mode=='margin':flag=primary['margin']<threshold
    elif mode=='disagree':flag=primary['top']!=primary['baseline'] or primary['score']<threshold
    elif mode=='layout':flag=primary['ratio']>threshold
    else:raise ValueError(mode)
    return ['psm6',view] if flag else ['psm6']
def evaluate(rows,policy):
    n=len(rows);c=C.Counter();times=[]
    for row in rows:
        views=acquire(row,policy);pred=select(row,views,policy[3],policy[4]); gold=row['target']
        reachable=gold!='None' and any(gold in row['views'][v]['vals'] for v in views)
        c['present']+=gold!='None';c['reachable']+=reachable;c['correct']+=pred is not None and pred==gold
        c['wrong']+=pred is not None and pred!=gold;c['abstain']+=pred is None;c['calls']+=len(views)
        c['extra_calls']+=len(views)-1
        c['failed_calls']+=sum(row['views'][v]['failed'] for v in views)
        times.append(sum(row['views'][v]['seconds'] for v in views))
    return dict(c,n=n,accuracy=c['correct']/n,conditional=c['correct']/max(1,c['reachable']),
        f1=2*c['correct']/max(1,c['present']+c['correct']+c['wrong']),mean_calls=c['calls']/n,
        median_seconds=statistics.median(times),p95_seconds=float(np.quantile(times,.95)),mean_seconds=statistics.mean(times))
def policy_search(dev):
    policies=[]
    for alt,bonus,cut in itertools.product(VIEWS[1:],(0,.05,.10), (0,.65,.8,.9)):
        policies.append(('always',alt,0,bonus,cut))
        for mode,thresholds in [('margin',(.02,.05,.1,.2,.4)),('confidence',(.6,.75,.85,.95)),('disagree',(0,.7,.85)),('layout',(2.,3.,4.))]:
            policies.extend((mode,alt,t,bonus,cut) for t in thresholds)
    scored=[(p,evaluate(dev,p)) for p in policies]
    # Fixed call-count ceiling chosen in advance; dev only. Favor exact F1 then cost.
    def best(fn):return max(((p,m) for p,m in scored if fn(p,m)),key=lambda t:(t[1]['f1'],-t[1]['wrong'],-t[1]['calls'],str(t[0])))
    return {'fixed_two':best(lambda p,m:p[0]=='always')[0],
            'adaptive_budget_1_5':best(lambda p,m:p[0] not in ('always','all') and m['mean_calls']<=1.5)[0],
            'adaptive_budget_1_75':best(lambda p,m:p[0] not in ('always','all') and m['mean_calls']<=1.75)[0]}
def run(folder,output):
    data,audit=s.load(folder);old={r['family'] for r in s.choose(data['test'])}
    dev=s.choose(data['dev'],28);test=s.choose([r for r in data['test'] if r['family'] not in old],44)
    assert len(dev)==28 and len(test)==44 and not ({r['family'] for r in test}&old)
    assert not ({r['family'] for r in dev}&{r['family'] for r in test})
    seal=dict(dev=s.H([r['key'] for r in dev]),test=s.H([r['key'] for r in test]),old=s.H(sorted(old)),counts=[len(dev),len(test)])
    (output/'seal.json').write_text(json.dumps(seal,indent=2))
    model=b.fit(data['train'],True,'total_price')
    d=collect(folder,dev,model)
    selected=policy_search(d)
    policies={v:('single',v,0,0,0) for v in VIEWS}
    policies.update(selected);policies['all_three_unselected']=('all','psm6',0,.05,0)
    (output/'frozen-policies.json').write_text(json.dumps(policies,indent=2))
    t=collect(folder,test,model)
    # Local cache stays private, used only for independent deterministic score replay.
    (output/'private-cache.json').write_text(json.dumps(dict(dev=d,test=t)))
    return result(d,t,policies,seal,audit)
def result(d,t,policies,seal,audit):
    def paired(rows,policy):
        base=policies['psm6'];res=C.Counter()
        for r in rows:
            a=select(r,acquire(r,base),base[3],base[4]);z=select(r,acquire(r,policy),policy[3],policy[4]);g=r['target']
            res['rescued']+=a!=g and z==g;res['regressed']+=a==g and z!=g
        return dict(res)
    return dict(milestone=2,pin=s.PIN,source_hashes=s.SHA,seal=seal,audit=audit,policies=policies,
        dev={k:evaluate(d,p) for k,p in policies.items()},test={k:dict(evaluate(t,p),**paired(t,p)) for k,p in policies.items()},
        dev_policy_search='fixed call ceilings; maximize F1 then fewer errors then calls; dev only',authority=False,runtime_llm_tokens=0)
if __name__=='__main__':
    output=Path(sys.argv[2]);output.mkdir(exist_ok=True)
    if len(sys.argv)>3 and sys.argv[3]=='replay':
        c=json.loads((output/'private-cache.json').read_text());pol=json.loads((output/'frozen-policies.json').read_text());seal=json.loads((output/'seal.json').read_text())
        # Re-select dev policies and check test remains untouched during selection.
        assert {k:list(v) for k,v in policy_search(c['dev']).items()}=={k:pol[k] for k in policy_search(c['dev'])}
        r=result(c['dev'],c['test'],pol,seal,{'train_same_family_as_test':423})
    else:r=run(Path(sys.argv[1]),output)
    print(json.dumps(r,sort_keys=True,indent=2))
