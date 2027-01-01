"""Paired SROIE receipt total evaluation. Raw receipts stay local."""
from pathlib import Path
from io import BytesIO
import collections as C, csv, hashlib, json, os, re, sys, subprocess, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from receipt import *
import benchmark as m0
PIN='bffe40c26759f3376ec2b3ae9031dbba54cd587c'
SHA={'train':'b18c16b4d8481e5e4537a1700e4616907fe4acd92d6362a7e430b0e866213887','test':'04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2'}
def sha_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def H(x):return hashlib.sha256(str(x).encode()).hexdigest()
def ref_tokens(words,boxes,size):
    # Mirror provides text-line/phrase boxes, not genuine char-level segmentation.
    # Split whitespace, use proportional horizontal subboxes. This is an approximation.
    out=[]
    assert len(words)==len(boxes)
    for t,b in zip(words,boxes):
        if len(b)!=4:raise ValueError('box')
        x1,y1,x2,y2=b
        if x2<x1 or y2<y1:raise ValueError('box')
        for m in re.finditer(r'\S+',t):
            a,z=m.span();width=x2-x1
            out.append(dict(text=m.group(),x1=x1+width*a/max(1,len(t)),x2=x1+width*z/max(1,len(t)),y1=y1,y2=y2))
    return out
def company_key(s):return re.sub(r'[^a-z0-9]','',norm(str(s)))
def load(folder):
    rows=[]
    for s,sha in SHA.items():
        p=folder/(s+'.parquet');assert sha_file(p)==sha
        tbl=pq.read_table(p,columns=['key','image_size','entities','words','bboxes'])
        for i,x in enumerate(tbl.to_pylist()):
            size=(x['image_size']['width'],x['image_size']['height'])
            w=ref_tokens(x['words'],x['bboxes'],size)
            cs=candidates(w,size)
            # Merchant and exact normalized text/template are split keys only, never features.
            sig=' '.join(norm(t) for t in x['words'])
            rows.append(dict(split=s,index=i,key=x['key'],merchant=company_key(x['entities']['company']),target={'total_price':amount(x['entities']['total'])},
                 cs=cs,sig=H(sig),template=H(re.sub(r'\d+','D',sig)),size=size))
    # Transitive components across merchant, exact normalized and digit-masked text.
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for typ in ('merchant','sig','template'):
            k=(typ,r[typ])
            if not r[typ]:continue
            if k in seen:parent[root(seen[k])]=root(i)
            else:seen[k]=i
    groups=C.defaultdict(list)
    for i,r in enumerate(rows):groups[root(i)].append(r)
    out=C.defaultdict(list);audit=C.Counter()
    for rr in groups.values():
        family=H(sorted(x['key'] for x in rr))
        splits={x['split'] for x in rr}
        for r in rr:
            r['family']=family
            if r['split']=='train' and 'test' in splits:
                audit['train_same_family_as_test']+=1;continue
            sp='test' if r['split']=='test' else 'dev' if int(family[:8],16)%5==0 else 'train'
            out[sp].append(r)
    return out,dict(audit)
def choose(rr,n=80):
    by=C.defaultdict(list)
    for r in rr:by[r['family']].append(r)
    keys=sorted(by,key=lambda x:H('sample:'+x))[:n]
    return [min(by[k],key=lambda r:H('row:'+r['key'])) for k in keys]
def ocr(image,psm=6):
    # Local request to tesseract, no network. Bounded per image and one CPU thread.
    buff=BytesIO();image.save(buff,format='PNG')
    r=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm',str(psm),'tsv'],
        input=buff.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=20,check=True,
        env=dict(os.environ,OMP_THREAD_LIMIT='1'))
    words=[]
    for d in csv.DictReader(r.stdout.decode('utf-8',errors='replace').splitlines(),delimiter='\t'):
        if not d.get('text','').strip() or d['level']!='5':continue
        x,y,w,h=(int(d[k]) for k in ('left','top','width','height'))
        if w<=0 or h<=0:continue
        words.append(dict(text=d['text'],x1=x,y1=y,x2=x+w,y2=y+h))
    return words
def need_recheck(pred,base):
    # Fixed before image OCR. One alternate observation only for disagreement or low score.
    v,p=pred
    return v is None or p<.80 or v!=base
def metrics(rows,preds,threshold=0.0):
    q=m0.metrics(rows,preds,threshold,'total_price')
    q['ranking_given_candidate']=q.get('correct',0)/max(1,q.get('candidate_reachable',0))
    q['wrong_accepted']=q.get('wrong',0)
    return q
def model_fit(tr,dev,rich):
    model=m0.fit(tr,rich,'total_price');pred=m0.score(model,dev,rich)
    grid={t:metrics(dev,pred,t) for t in (0.,.4,.5,.6,.7,.8,.9,.95,.98)}
    cut=max(grid,key=lambda t:(grid[t]['f1'],t))
    return model,cut,grid[cut]
def main(folder,cordfolder):
    data,audit=load(folder);sample=choose(data['test'])
    # Source reference has gold from official SROIE; CORD M0 model independently fitted.
    cord,q=m0.data(cordfolder);cord_model,cord_cut,corddev=model_fit(cord['train'],cord['validation'],True)
    local={}
    for rich in (False,True):local[rich]=model_fit(data['train'],data['dev'],rich)
    out={};refs=[dict(r) for r in sample];actual=[]
    print('split counts',[(k,len(v),len({r['family'] for r in v})) for k,v in data.items()],'sample',len(sample),file=sys.stderr)
    # Load only chosen images by row-group scanning; never emit images or raw words.
    idx={r['index']:r for r in sample};images={};offset=0
    pf=pq.ParquetFile(folder/'test.parquet')
    for batch in pf.iter_batches(batch_size=8,columns=['image']):
        for i,x in enumerate(batch.to_pylist()):
            if offset+i in idx:images[offset+i]=x['image']['bytes']
        offset+=batch.num_rows
    assert len(images)==len(sample)
    rechecked=0;fail=0;fail_alt=0;ocr_times=[];alt_times=[];alt=[];primary_preds=[]
    rich_model,rich_cut,_=local[True]
    for i,r in enumerate(sample):
        raw=images[r['index']]
        with Image.open(BytesIO(raw)) as im:
            img=im.convert('RGB');assert img.size==tuple(r['size'])
            try:
                t=time.perf_counter();words=ocr(img,6);ocr_times.append(time.perf_counter()-t)
            except (subprocess.SubprocessError,ValueError):words=[];fail+=1
            a=dict(r,cs=candidates(words,img.size));actual.append(a)
            pred=m0.score(rich_model,[a],True)[0];primary_preds.append(pred);base=baseline(a['cs'],'total_price')
            # Alternate OCR restricted to candidate region, no gold used.
            if need_recheck(pred,base) and words:
                chosen=[c for c in a['cs'] if c['value']==pred[0]]
                if chosen:
                    center=max(chosen,key=lambda c:lexical(c,'total_price'))['y']
                    h=img.height;upper=max(0,int((center-.10)*h));lower=min(h,int((center+.10)*h))
                    if lower>upper:
                        rechecked+=1
                        try:
                            t=time.perf_counter();w2=ocr(img.crop((0,upper,img.width,lower)),11);alt_times.append(time.perf_counter()-t)
                            for v in w2:v['y1']+=upper;v['y2']+=upper
                            a2=dict(r,cs=candidates(w2,img.size))
                            p2=m0.score(rich_model,[a2],True)[0]
                            # Replace only if second view yields a stronger score with a total cue.
                            # This is still a ranking heuristic, not verified truth.
                            cue=any(c['value']==p2[0] and lexical(c,'total_price') for c in a2['cs'])
                            if cue and p2[1]>pred[1]:pred=p2
                        except (subprocess.SubprocessError,ValueError):fail_alt+=1
            alt.append(pred)
        if (i+1)%10==0:print('OCR',i+1,'/',len(sample),file=sys.stderr)
    for mode,rr in [('reference',refs),('ocr',actual)]:
        out[mode]={'handwritten':metrics(rr,[(baseline(r['cs'],'total_price'),1.) for r in rr])}
        out[mode]['cord_transfer']=metrics(rr,m0.score(cord_model,rr,True),cord_cut)
        for rich in (False,True):
            model,cut,_=local[rich];out[mode]['sroie_structural' if rich else 'sroie_lexical']=metrics(rr,m0.score(model,rr,rich),cut)
    # For the alternate view, candidate recall cannot be attributed to original OCR; report ranking
    # only on primary reachable targets separately, and exact outcome with paired inputs.
    adaptive=metrics(actual,alt,rich_cut)
    adaptive.pop('ranking_given_candidate',None);adaptive.pop('candidate_reachable',None)
    correct=lambda r,v:v[1]>=rich_cut and v[0] is not None and v[0]==r['target']['total_price']
    adaptive['rescued']=sum(not correct(r,a) and correct(r,b) for r,a,b in zip(actual,primary_preds,alt))
    adaptive['regressed']=sum(correct(r,a) and not correct(r,b) for r,a,b in zip(actual,primary_preds,alt))
    adaptive['changed_prediction']=sum(a!=b for a,b in zip(primary_preds,alt))
    result=dict(milestone=1,source_pin=PIN,hashes=SHA,split_counts={k:dict(rows=len(v),families=len({r['family'] for r in v})) for k,v in data.items()},
        audit=audit,sample_count=len(sample),sample_digest=H([r['key'] for r in sample]),cord_transfer_threshold=cord_cut,
        sroie_thresholds={'lexical':local[False][1],'structural':rich_cut},results=out,adaptive=adaptive,
        rechecks=rechecked,ocr_failures=fail,alternate_failures=fail_alt,authority=False,runtime_llm_tokens=0)
    timing=dict(ocr_images=len(ocr_times),ocr_median_sec=float(np.median(ocr_times)),ocr_p95_sec=float(np.quantile(ocr_times,.95)),
       rechecks=len(alt_times),alternate_median_sec=float(np.median(alt_times)) if alt_times else None)
    return result,timing
if __name__=='__main__':
    r,t=main(Path(sys.argv[1]),Path(sys.argv[2]));print(json.dumps(r,sort_keys=True,indent=2))
    Path(sys.argv[3]).write_text(json.dumps(t,sort_keys=True,indent=2)+'\n')
