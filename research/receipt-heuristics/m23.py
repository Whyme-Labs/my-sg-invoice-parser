"""Paired synthetic receipt OCR diagnostics. No production integration."""
import collections as C, csv, hashlib, io, json, math, os, re, statistics as S, subprocess, sys, time, unicodedata
from pathlib import Path
from decimal import Decimal, InvalidOperation
from PIL import Image, ImageOps
import pyarrow.parquet as pq
PIN='ed46e02b9b1136f6b54847c1d4bce9e94d11e55c'
SHA='f18570249bbb827b0c7c80887daab1caaa64ec03e676e6f640944dbcdd40ba66'
BEST_PIN='62367fe704461011109aafb29855b0ebb74b6f3d'
MODELS={'fast':'7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2','best':'8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba'}
FAST=Path('/usr/share/tesseract-ocr/5/tessdata')
SEED='m23-paired-recognition-held-v1'
LOCALES=('US','UK','DE','IT','FR')
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def dg(x):return sha(canon(x).encode())
def norm(s):return unicodedata.normalize('NFKC',s).casefold().strip()
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,p[j]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
def amount(s,locale):
    s=norm(s).strip('€$£').strip()
    pat=r'\d{1,3}(?:[., ]\d{3})+|\d+'
    sep=',' if locale in ('DE','IT','FR') else '.'
    group=('.', ' ') if sep==',' else (',',' ')
    if not re.fullmatch(r'(?:'+pat+r')'+re.escape(sep)+r'\d{2}',s):return None
    a,b=s.rsplit(sep,1)
    if any(c in a for c in group):
        if not re.fullmatch(r'\d{1,3}(?:['+re.escape(''.join(group))+r']\d{3})+',a):return None
    elif not a.isdigit():return None
    try:return int(Decimal(''.join(c for c in a if c.isdigit())+'.'+b)*100)
    except InvalidOperation:return None
def choose(p):
    r=p.read(columns=['id','locale','fields','font','split_policy','words','words_photo','degradations']).to_pylist()
    assert len(r)==1000 and len({x['id'] for x in r})==1000
    groups=C.defaultdict(list)
    for i,x in enumerate(r):
        f=json.loads(x['fields']);key=norm(f['merchant'])
        assert x['locale']==f['locale'] and x['split_policy']=='heldout-font+vocab+merchants'
        groups[key].append(i)
    seen=set();selected=[]
    for locale in LOCALES:
        cand=sorted((i for i,x in enumerate(r) if x['locale']==locale),key=lambda i:dg([SEED,r[i]['id']]))
        for i in cand:
            k=norm(json.loads(r[i]['fields'])['merchant'])
            if k in seen:continue
            selected.append(i);seen.add(k)
            if sum(r[j]['locale']==locale for j in selected)==8:break
    assert len(selected)==40
    return selected,dict(source_pin=PIN,source_sha=SHA,source_rows=len(r),merchant_groups=len(groups),seed=SEED,selected=len(selected),by_locale=dict(C.Counter(r[i]['locale'] for i in selected)),selection=dg([r[i]['id'] for i in selected]),labels=dg([[r[i]['words'],r[i]['words_photo'],json.loads(r[i]['fields'])['total']] for i in selected]),source_model_hashes=MODELS,source_best_pin=BEST_PIN)
def ocr(im,model,psm=6):
    buf=io.BytesIO();im.save(buf,format='PNG');t=time.perf_counter()
    try:
        p=subprocess.run(['tesseract','stdin','stdout','--tessdata-dir',str(model),'-l','eng','--psm',str(psm),'-c','tessedit_create_tsv=1'],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=35,check=True,env=dict(os.environ,OMP_THREAD_LIMIT='1'))
        out=[]
        for x in csv.DictReader(p.stdout.decode('utf8','replace').splitlines(),delimiter='\t'):
            if x['level']!='5' or not x['text'].strip():continue
            a,b,w,h=(int(x[k]) for k in ('left','top','width','height'))
            if w>0 and h>0:out.append(dict(text=x['text'],box=[a,b,a+w,b+h],conf=float(x['conf'])))
        return dict(words=out,failed=False,seconds=round(time.perf_counter()-t,3))
    except (ValueError,KeyError,subprocess.SubprocessError):
        return dict(words=[],failed=True,seconds=round(time.perf_counter()-t,3))
def box(g):return [float(g[k]) for k in ('x0','y0','x1','y1')]
def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    ar=(a[2]-a[0])*(a[3]-a[1]);br=(b[2]-b[0])*(b[3]-b[1])
    return area/max(1,min(ar,br))
def score(gold,obs,locale,total):
    # One OCR token at most one gold word. Matching is purely geometric, never text-driven.
    matches=C.defaultdict(list);unmatched=0
    for w in obs:
        candidates=[(overlap(box(g),w['box']),i) for i,g in enumerate(gold)]
        val,i=max(candidates,default=(0,-1))
        if val>=.5:matches[i].append(w)
        else:unmatched+=1
    out=C.Counter(gold=len(gold),ocr=len(obs),unmatched_ocr=unmatched)
    for i,g in enumerate(gold):
        a=norm(g['text']);b=''.join(norm(w['text']) for w in sorted(matches[i],key=lambda x:x['box'][0]));n=ed(a,b)
        out['chars']+=len(a);out['edits']+=n;out['located']+=bool(matches[i]);out['exact']+=bool(a and a==b)
        if amount(a,locale) is not None:
            out['amount_words']+=1;out['amount_located']+=bool(matches[i]);out['amount_exact']+=amount(a,locale)==amount(b,locale)
    out['total_reachable']=int(any(amount(x['text'],locale)==total for x in obs))
    # Multiset exact recall is independent of potentially inaccurate photo boxes.
    a=C.Counter(norm(g['text']) for g in gold);b=C.Counter(norm(w['text']) for w in obs)
    out['bag_exact']=sum((a&b).values())
    return dict(out)
def gate(v):
    # Fixed without labels. Re-read if the observed confidence distribution signals poor recognition.
    conf=[w['conf'] for w in v['words']]
    return len(conf)<12 or S.median(conf)<75 or sum(x<50 for x in conf)/len(conf)>.25
def crop_gold(im,g):
    a,b,c,d=box(g);pad=max(2,round((d-b)*.17));a=max(0,math.floor(a)-pad);b=max(0,math.floor(b)-pad);c=min(im.width,math.ceil(c)+pad);d=min(im.height,math.ceil(d)+pad)
    if c<=a or d<=b:return None
    cr=im.crop((a,b,c,d)).convert('L');scale=min(4,max(1,round(40/max(1,cr.height))))
    return ImageOps.expand(cr.resize((cr.width*scale,cr.height*scale),Image.Resampling.LANCZOS),border=8,fill=255)
def collect(root,p,selected):
    cache=root/'obs.jsonl';done={x['id']:x for x in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
    offset=0
    for batch in p.iter_batches(batch_size=8):
        for j,r in enumerate(batch.to_pylist()):
            if offset+j not in selected or r['id'] in done:continue
            ims={v:Image.open(io.BytesIO(r['image_'+v]['bytes'])).convert('RGB') for v in ('clean','photo')}
            gs={v:json.loads(r['words' if v=='clean' else 'words_photo']) for v in ims}
            assert len(gs['clean'])==len(gs['photo']) and [x['text'] for x in gs['clean']]==[x['text'] for x in gs['photo']]
            f=json.loads(r['fields']);total=int(Decimal(str(f['total']))*100);loc=r['locale']
            result=dict(id=r['id'],locale=loc,degradations=r['degradations'],scores={},times={},failed={},oracle={})
            for v,model in [('clean_fast',FAST),('photo_fast',FAST),('photo_best',root/'best')]:
                typ=v.split('_')[0];o=ocr(ims[typ],model);result['scores'][v]=score(gs[typ],o['words'],loc,total);result['times'][v]=o['seconds'];result['failed'][v]=o['failed']
                if v=='photo_fast':result['trigger']=gate(o)
            result['scores']['adaptive']=result['scores']['photo_best' if result['trigger'] else 'photo_fast']
            # Source boxes only in this explicitly oracle-assisted recognition experiment.
            idx=[i for i,g in enumerate(gs['clean']) if amount(g['text'],loc) is not None]
            idx=sorted(idx,key=lambda i:dg([SEED,r['id'],i]))[:2]
            for typ in ims:
                for model in ('fast','best'):
                    if typ=='clean' and model=='best':continue
                    k=typ+'_'+model;cnt=C.Counter()
                    for i in idx:
                        g=gs[typ][i];c=crop_gold(ims[typ],g)
                        if c is None:continue
                        o=ocr(c,FAST if model=='fast' else root/'best',7)
                        pred=''.join(x['text'] for x in o['words'])
                        cnt['n']+=1;cnt['exact']+=amount(pred,loc)==amount(g['text'],loc);cnt['failed']+=o['failed']
                    result['oracle'][k]=dict(cnt)
            with cache.open('a') as h:h.write(canon(result)+'\n')
            done[r['id']]=result
            print('completed',len(done),file=sys.stderr,flush=True)
        offset+=batch.num_rows
    assert len(done)==len(selected)
    return [done[x] for x in sorted(done)]
def agg(rows):
    metrics={}
    for k in rows[0]['scores']:
        c=C.Counter()
        for r in rows:c.update(r['scores'][k])
        metrics[k]=dict(c,spatial_word_accuracy=c['exact']/c['gold'],spatial_char_error=c['edits']/c['chars'],bag_word_recall=c['bag_exact']/c['gold'],amount_accuracy=c['amount_exact']/max(1,c['amount_words']))
    n=C.Counter()
    for r in rows:
        a,b=r['scores']['photo_fast'],r['scores']['photo_best']
        n['total_rescue']+=not a['total_reachable'] and b['total_reachable'];n['total_regression']+=a['total_reachable'] and not b['total_reachable']
        n['trigger']+=r['trigger']
    oracles={}
    for k in rows[0]['oracle']:
        c=C.Counter()
        for r in rows:c.update(r['oracle'][k])
        oracles[k]=dict(c)
    return dict(n=len(rows),metrics=metrics,paired=dict(n),oracle_crops=oracles,mean_seconds={k:S.mean(r['times'][k] for r in rows) for k in rows[0]['times']},failure_counts={k:sum(r['failed'][k] for r in rows) for k in rows[0]['failed']},adaptive_mean_seconds=S.mean(r['times']['photo_fast']+r['trigger']*r['times']['photo_best'] for r in rows))
def run(root):
    pth=root/'eval0.parquet';assert sha(pth.read_bytes())==SHA
    assert sha((FAST/'eng.traineddata').read_bytes())==MODELS['fast'] and sha((root/'best/eng.traineddata').read_bytes())==MODELS['best']
    p=pq.ParquetFile(pth);sel,seal=choose(p)
    (root/'seal.json').write_text(canon(seal)+'\n')
    obs=collect(root,p,sel)
    out=dict(seal=seal,aggregate=agg(obs),by_locale={k:agg([r for r in obs if r['locale']==k]) for k in LOCALES},limitations='Synthetic only, 40 distinct exact generated merchant names from one eval shard, no independent real receipts. Source font and vocabulary disjoint claim not independently verified. Spatial token matching may be distorted by perspective; bag word recall is separate. Total reach is not correct field prediction; oracle crop is not deployable. No new training.')
    print(json.dumps(out,sort_keys=True,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
