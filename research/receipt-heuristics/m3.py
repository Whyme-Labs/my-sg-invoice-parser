"""M3 numeric recovery experiment. Actual local OCR; source evidence is never exported."""
from pathlib import Path
from io import BytesIO
import re,json,sys,collections as C,itertools,statistics,subprocess,time
import numpy as np
from PIL import Image
from receipt import amount,norm,geometry,candidates,lexical,features
import sroie as s
import benchmark as b
import m2
# Require observed decimal punctuation and digits; only recover numeric text, never invent amount.
DECIMAL=re.compile(r'^(?:rm|myr|sgd|s\$|\$)?-?\d+(?:[,.]\d{3})*[,.]\d{2}$',re.I)
CONFUSIONS={'o':'0','i':'1','l':'1','s':'5','b':'8'}
TOTAL=re.compile(r'\b(?:grand\s+total|total\s+(?:amount|due|payable)|amount\s+(?:due|payable)|jumlah\s+(?:besar|bayaran)|jumlah|total)\b',re.I)
EXCLUDE=re.compile(r'\b(?:sub\s*total|tax|gst|sst|cash|change|saving|savings|discount|qty|quantity|items?|rounding)\b',re.I)
def word(t):
    return dict(text=t[0],x1=t[1],y1=t[2],x2=t[3],y2=t[4])
def adjacent(a,z):
    h=max(1,min(a[4]-a[2],z[4]-z[2]))
    return -.3*h<=z[1]-a[3]<=.65*h and abs((a[2]+a[4])-(z[2]+z[4]))<=1.1*h
def repairs(words,size,max_variants=32):
    """Generate alternatives with exact source boxes, bounded and explicitly typed."""
    rows=geometry(words);variants=[]
    # Geometry only; remove original components for each variant before scoring.
    for i,row in enumerate(rows):
        for j,t in enumerate(row):
            for n in (2,3):
                part=row[j:j+n]
                if len(part)!=n or not all(adjacent(a,z) for a,z in zip(part,part[1:])):continue
                st=''.join(x[0] for x in part)
                if not DECIMAL.fullmatch(st) or amount(st) is None:continue
                if not any('.' in x[0] or ',' in x[0] for x in part):continue
                if all(amount(x[0]) is not None for x in part) and not any(re.search(r'[,.]$',x[0]) or re.match(r'^[,.]',x[0]) for x in part):continue
                variants.append((i,j,n,st,'join'))
            # Single look-alike, decimal punctuation present, at least 2 observed digits.
            if re.search(r'[,.]',t[0]) and sum(c.isdigit() for c in t[0])>=2:
                for k,c in enumerate(t[0]):
                    if c not in CONFUSIONS:continue
                    st=t[0][:k]+CONFUSIONS[c]+t[0][k+1:]
                    if DECIMAL.fullmatch(st) and amount(st) is not None:
                        variants.append((i,j,1,st,'substitute'))
    out=[];seen=set()
    for i,j,n,st,kind in variants[:max_variants]:
        row=rows[i];part=row[j:j+n]
        merged=(st,min(x[1] for x in part),min(x[2] for x in part),max(x[3] for x in part),max(x[4] for x in part))
        k=(kind,merged)
        if k in seen:continue
        seen.add(k)
        ws=[word(x) for p,rr in enumerate(rows) for q,x in enumerate(rr) if not(p==i and j<=q<j+n)]+[word(merged)]
        cs=candidates(ws,size)
        hit=[c for c in cs if c['box']==merged[1:] and c['value']==amount(st)]
        for c in hit:out.append(dict(kind=kind,candidate=c,context=cs,parts=[x[1:] for x in part]))
    return out
def score_candidates(model,cs):
    vec,clf,*_=model
    if not cs:return {}
    probs=clf.predict_proba(vec.transform([features(c,cs,True) for c in cs]))[:,1]
    out={}
    for c,p in zip(cs,probs):
        k=str(c['value']);out[k]=max(out.get(k,0.),float(p))
    return out
def repaired_scores(model,rr):
    vec,clf,*_=model
    if not rr:return {'join':{},'substitute':{}}
    x=vec.transform([features(r['candidate'],r['context'],True) for r in rr])
    probs=clf.predict_proba(x)[:,1];out={'join':{},'substitute':{}}
    for r,p in zip(rr,probs):
        val=str(r['candidate']['value']);group=out[r['kind']];group[val]=max(group.get(val,0.),float(p))
    return out
def bbox(words,size):
    rows=geometry(words);choices=[];w,h=size
    for row in rows:
        txt=' '.join(t[0] for t in row);match=TOTAL.search(txt)
        if not match or EXCLUDE.search(txt):continue
        y1=min(t[2] for t in row);y2=max(t[4] for t in row)
        height=max(1,y2-y1)
        # More explicit "grand total", "amount due" before generic total; then lower row.
        strong=len(match.group().split())>1
        if height>h*.2:continue
        choices.append((strong,(y1+y2)/2,y1,y2,height))
    if not choices:return None
    _,_,lo,hi,hh=max(choices)
    lo=max(0,int(lo-.45*hh));hi=min(h,int(hi+.45*hh)+1)
    return (0,lo,w,hi) if hi>lo else None
def read_ocr(img,psm):
    try:return s.ocr(img,psm),False
    except (subprocess.SubprocessError,ValueError):return [],True
def record(img,model):
    start=time.perf_counter();words,fail=read_ocr(img,6)
    cs=candidates(words,img.size);raw=score_candidates(model,cs);t0=time.perf_counter()-start
    start=time.perf_counter();rr=repairs(words,img.size);repaired=repaired_scores(model,rr);tr=time.perf_counter()-start
    alt=m2.observe(img,'contrast4',model);altvals={k:x[0] for k,x in alt['vals'].items()}
    region=bbox(words,img.size);crop={};tf=0.;crop_fail=False
    if region:
        start=time.perf_counter();w2,crop_fail=read_ocr(img.crop(region),7)
        for x in w2:x['y1']+=region[1];x['y2']+=region[1]
        # Keep primary words outside the cropped band for contextual/rank features.
        # Only score candidates whose boxes originate in the actual crop.
        retained=[x for x in words if not region[1]<=((x['y1']+x['y2'])/2)<region[3]]
        cx=candidates(retained+w2,img.size)
        vec,clf,*_=model
        if cx:
            p=clf.predict_proba(vec.transform([features(c,cx,True) for c in cx]))[:,1]
            boxes={(float(x['x1']),float(x['y1']),float(x['x2']),float(x['y2'])) for x in w2}
            for c,z in zip(cx,p):
                if c['box'] in boxes:val=str(c['value']);crop[val]=max(crop.get(val,0.),float(z))
        tf=time.perf_counter()-start
    return dict(raw=raw,join=repaired['join'],substitute=repaired['substitute'],whole=altvals,crop=crop,region=region is not None,
       t0=t0,tr=tr,tw=alt['seconds'],tc=tf,fail=fail,whole_fail=alt['failed'],crop_fail=crop_fail)
def collect(folder,rows,model):
    images=m2.inputs(folder,rows);out=[]
    for i,r in enumerate(rows):
        with Image.open(BytesIO(images[r['key']])) as source:
            im=source.convert('RGB');assert im.size==tuple(r['size'])
            x=record(im,model)
        out.append(dict(key=s.H(r['key']),target=str(r['target']['total_price']),**x))
        if (i+1)%5==0:print('OCR',i+1,'/',len(rows),file=sys.stderr,flush=True)
    return out
def acquire(r,kind,trigger):
    if kind=='none':return None
    # Fixed threshold on initial observed raw score. All compared selective modes use
    # identical trigger regardless of alternative or repaired scores.
    if trigger is not None and max(r['raw'].values(),default=0.)>=trigger:return None
    if kind=='whole':return 'whole'
    if kind=='label':return 'crop' if r['region'] else 'whole'
    raise ValueError(kind)
def decide(r,mode,kind,trigger,penalty,bonus,cut):
    alt=acquire(r,kind,trigger)
    values=dict(r['raw']);rawset=set(values)
    for typ in ('join','substitute'):
        if mode not in (typ,'both'):continue
        for n,p in r[typ].items():values[n]=max(values.get(n,-1.),p-penalty)
    # Multiple repairs of same amount not independent evidence. Only actual separate
    # OCR view earns optional consensus bonus; not proof of correct amount.
    if alt:
        for n,p in r[alt].items():
            values[n]=max(values.get(n,-1.),p)+(bonus if n in rawset else 0.)
    best=min(values,key=lambda n:(-values[n],int(n))) if values else None
    return best if best is not None and values[best]>=cut else None,set(values),alt
def evaluate(rows,p):
    c=C.Counter();times=[]
    for r in rows:
        pred,vals,alt=decide(r,*p);g=r['target'];c['present']+=g!='None';c['reachable']+=g in vals
        c['correct']+=pred is not None and pred==g;c['wrong']+=pred is not None and pred!=g;c['abstain']+=pred is None
        c['extra_calls']+=alt is not None;c['crop_calls']+=alt=='crop';c['whole_calls']+=alt=='whole'
        c['extra_repair_candidates']+=len(vals-set(r['raw'])-set(r[alt] if alt else {}))
        c['failed_calls']+=r['fail']+(r['crop_fail'] if alt=='crop' else r['whole_fail'] if alt=='whole' else False)
        times.append(r['t0']+(r['tr'] if p[0]!='raw' else 0.)+(r['tc'] if alt=='crop' else r['tw'] if alt=='whole' else 0.))
    return dict(c,n=len(rows),f1=2*c['correct']/max(1,c['present']+c['correct']+c['wrong']),conditional=c['correct']/max(1,c['reachable']),calls=len(rows)+c['extra_calls'],mean_seconds=statistics.mean(times),median_seconds=statistics.median(times),p95_seconds=float(np.quantile(times,.95)))
def select(dev):
    # Common cutoffs for every ablation; select a single penalty and consensus bonus
    # using dev only, objective F1 then fewer wrong, no held label use.
    grid=[]
    for pen,bonus in itertools.product((0.,.05,.10,.20),(0.,.05,.10)):
        q=('both','label',None,pen,bonus,.65);grid.append((q,evaluate(dev,q)))
    q,z=max(grid,key=lambda t:(t[1]['f1'],-t[1]['wrong'],t[0][3],-t[0][4]))
    pen,bonus=q[3:5]
    policies={}
    for cutoff in (0.,.65):
        suffix='all' if cutoff==0 else 'cut'
        for mode in ('raw','join','substitute','both'):
            policies[f'{mode}_single_{suffix}']=(mode,'none',None,pen,bonus,cutoff)
        for mode in ('raw','both'):
            for kind in ('whole','label'):
                for trigger in (None,.75): # matched exact calls for each alternative
                    policies[f'{mode}_{kind}_{"fixed" if trigger is None else "selective"}_{suffix}']=(mode,kind,trigger,pen,bonus,cutoff)
    return policies
def aggregate(dev,test,policies,seal,audit,reference):
    def paired(rows,p,base):
        a=C.Counter()
        for r in rows:
            q,va,_=decide(r,*base);z,vz,_=decide(r,*p);g=r['target']
            a['rescued']+=q!=g and z==g;a['regressed']+=q==g and z!=g
            a['newly_reachable']+=g not in va and g in vz
        return dict(a)
    return dict(milestone=3,pin=s.PIN,source_hashes=s.SHA,seal=seal,audit=audit,reference=reference,policies=policies,
        dev={k:evaluate(dev,p) for k,p in policies.items()},test={k:dict(evaluate(test,p),**paired(test,p,policies['raw_single_'+k.split('_')[-1]])) for k,p in policies.items()},
        authority=False,runtime_llm_tokens=0)
def main(folder,out):
    data,audit=s.load(folder);m1={r['family'] for r in s.choose(data['test'])}
    m2set={r['family'] for r in s.choose([r for r in data['test'] if r['family'] not in m1],44)}
    remaining=[r for r in data['test'] if r['family'] not in m1|m2set]
    dev=s.choose(data['dev'],28);test=s.choose(remaining,29)
    assert len(m1)==80 and len(m2set)==44 and len(test)==29
    assert not ({r['family'] for r in test}&(m1|m2set))
    seal=dict(dev=s.H([r['key'] for r in dev]),test=s.H([r['key'] for r in test]),excluded_m1=s.H(sorted(m1)),excluded_m2=s.H(sorted(m2set)),counts=[len(dev),len(test)])
    (out/'seal.json').write_text(json.dumps(seal,indent=2))
    model=b.fit(data['train'],True,'total_price');d=collect(folder,dev,model);p=select(d)
    (out/'frozen-policies.json').write_text(json.dumps(p,indent=2))
    t=collect(folder,test,model)
    reference={k:s.metrics(rows,b.score(model,rows,True),0.) for k,rows in [('dev',dev),('test',test)]}
    private=dict(dev=d,test=t,reference=reference,audit=audit)
    (out/'private-cache.json').write_text(json.dumps(private))
    return aggregate(d,t,p,seal,audit,reference)
if __name__=='__main__':
    out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    if len(sys.argv)>3 and sys.argv[3]=='replay':
        cache=json.loads((out/'private-cache.json').read_text());p=json.loads((out/'frozen-policies.json').read_text());seal=json.loads((out/'seal.json').read_text())
        assert {k:list(v) for k,v in select(cache['dev']).items()}==p
        r=aggregate(cache['dev'],cache['test'],p,seal,cache['audit'],cache['reference'])
    else:r=main(Path(sys.argv[1]),out)
    print(json.dumps(r,indent=2,sort_keys=True))
