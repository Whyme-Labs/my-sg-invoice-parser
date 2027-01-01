"""New Turkish field-box diagnostic. No training or production promotion."""
import json,sys,collections as C,hashlib,re,math,statistics,unicodedata
from pathlib import Path
from PIL import Image
from intake20 import load,verified
import m6,m7,m14,m15,m18,m19,receiptbench_intake as src
from receipt import geometry
F=('company','total_amount')
TUR_TOTAL=re.compile(r'(?i)\b(?:genel\s+toplam|toplam\s+tutar|ödenecek|odenecek|toplam|tutar|total)\b')
TUR_ANTI=re.compile(r'(?i)\b(?:ara\s+toplam|kdv|vergi|iskonto|indirim|nakit|para\s+üstü|para\s+ustu|toplam\s+kdv|tax|change|cash)\b')
CASH=re.compile(r'(?i)^(?:₺|TL|TRY|\*)\s*|\s*(?:₺|TL|TRY)$')
def money(s):
    # Exact printed cents, no guessed separator or inferred amount.
    s=unicodedata.normalize('NFKC',str(s)).strip()
    s=CASH.sub('',s).strip()
    if re.fullmatch(r'\d+[,.]\d{2}',s):return int(re.sub('[,.]','',s))
    if re.fullmatch(r'\d{1,3}(?:\.\d{3})+,\d{2}',s) or re.fullmatch(r'\d{1,3}(?:,\d{3})+\.\d{2}',s):
        return int(re.sub('[,.]','',s))
    return None
def mb(s):return m6.merchant_key(s)
def locale_total(views):
    pool=C.defaultdict(list)
    for key,v in views.items():
        for r in geometry(v['words']):
            line=' '.join(w[0] for w in r);cue=bool(TUR_TOTAL.search(line));anti=bool(TUR_ANTI.search(line));y=sum(w[2]+w[4] for w in r)/(2*len(r)*v['size'][1])
            for j,w in enumerate(r):
                n=money(w[0])
                if n is None:continue
                pre=' '.join(x[0] for x in r[:j])
                score=.20+.45*cue-.40*anti+.12*y+.12*(j==len(r)-1)+.12*bool(TUR_TOTAL.search(pre))
                pool[n].append((key,score))
    return {n:max(s for _,s in obs)+.06*(len({v for v,s in obs})-1) for n,obs in pool.items()}
def text_of(words):return ' '.join(' '.join(t[0] for t in row) for row in geometry(words))
def in_box(words,box):
    a,b,c,d=box
    kept=[]
    for w in words:
        iw=max(0,min(c,w['x2'])-max(a,w['x1']));ih=max(0,min(d,w['y2'])-max(b,w['y1']))
        area=max(1,(w['x2']-w['x1'])*(w['y2']-w['y1']))
        if iw*ih/area>=.5:kept.append(w)
    return kept
def decode_field(words,field):
    if field=='company':return mb(text_of(words)) or None
    vals={money(w['text']) for w in words};vals.discard(None)
    return next(iter(vals)) if len(vals)==1 else None
def scaled(im):
    r=min(1.,2400/max(im.size));return im.resize((max(1,round(im.width*r)),max(1,round(im.height*r))),Image.Resampling.LANCZOS) if r<1 else im
def acquire(im,tess,box):
    # Preserve actual annotated-image coordinates; EXIF orientation not assumed.
    p=scaled(im);sx=p.width/im.width;sy=p.height/im.height;out={}
    for lang in ('eng','tur'):
        v={}
        for key,psm in zip(('block','sparse'),(6,11)):
            w,fail,sec=m6.ocr(p,psm,lang,tess);v[key]=dict(words=w,size=p.size,failed=fail,seconds=sec)
        out[lang]=v
    fields={}
    for f,(a,b,c,d) in box.items():
        scaledbox=(a*sx,b*sy,c*sx,d*sy)
        local={lang:{k:decode_field(in_box(v['words'],scaledbox),f) for k,v in vv.items()} for lang,vv in out.items()}
        q=im.crop((max(0,math.floor(a)),max(0,math.floor(b)),min(im.width,math.ceil(c)),min(im.height,math.ceil(d))))
        q=scaled(q);w,fail,sec=m6.ocr(q,6,'tur',tess)
        fields[f]=dict(full_box_local=local,crop=decode_field(w,f),crop_failed=fail,crop_seconds=sec)
    return out,fields
def evaluate(data):
    out={k:{f:C.Counter() for f in F} for k in ('eng_prior','eng_locale','tur_locale','eng_box_oracle','tur_box_oracle','tur_crop_oracle')}
    paired={f:C.Counter() for f in F};times=C.Counter()
    for r in data:
        views=r['views'];eng=views['eng'];tur=views['tur'];gold=r['gold'];field=r['fields'];p={}
        p['eng_prior']={'company':m19.union_rank(eng)['union'],'total_amount':m15.total_scan(eng)}
        p['eng_locale']={'company':m19.union_rank(eng)['union'],'total_amount':locale_total(eng)}
        p['tur_locale']={'company':m19.union_rank(tur)['union'],'total_amount':locale_total(tur)}
        pred={k:{f:m15.rank(v) for f,v in fs.items()} for k,fs in p.items()}
        for k in ('eng_box_oracle','tur_box_oracle','tur_crop_oracle'):
            pred[k]={};p[k]={}
            for f in F:
                v=field[f]
                q=[x for x in v['full_box_local'][k[:3]].values() if x is not None] if k.endswith('box_oracle') else [v['crop']] if v['crop'] is not None else []
                p[k][f]={x:1. for x in q};pred[k][f]=q[0] if q and len(set(q))==1 else None
        for k,pp in pred.items():
            for f,c in out[k].items():
                g=gold[f];v=pp[f]
                if g is None:continue
                c['n']+=1;c['reach']+=g in p[k][f];c['accepted']+=v is not None;c['correct']+=v==g;c['wrong']+=v is not None and v!=g
        for f in F:
            g=gold[f]
            if g is None:continue
            a=pred['eng_prior'][f];b=pred['tur_locale'][f];c=pred['tur_crop_oracle'][f];t=paired[f]
            t['language_locale_rescue']+=a!=g and b==g;t['language_locale_regress']+=a==g and b!=g
            t['crop_reachable_when_full_missed']+=g not in p['tur_locale'][f] and g in p['tur_crop_oracle'][f]
            t['crop_correct_when_full_wrong']+=b!=g and c==g
        for lang,v in views.items():
            times[lang+'_calls']+=len(v);times[lang+'_fails']+=sum(x['failed'] for x in v.values());times[lang+'_seconds']+=sum(x['seconds'] for x in v.values())
        times['crop_calls']+=len(field);times['crop_fails']+=sum(x['crop_failed'] for x in field.values());times['crop_seconds']+=sum(x['crop_seconds'] for x in field.values())
    return dict(metrics={k:{f:dict(c,f1=2*c['correct']/max(1,c['n']+c['accepted'])) for f,c in fs.items()} for k,fs in out.items()},paired={f:dict(v) for f,v in paired.items()},calls=dict(times))
def run(root,prev):
    chosen,seal=load(root);assert json.loads((root/'seal.json').read_text())==json.loads(json.dumps(seal))
    tess=root/'tessdata'
    assert hashlib.sha256((tess/'tur.traineddata').read_bytes()).hexdigest()=='7393381111e1152420fc4092cb44eef4237580d21b92bf30d7d221aad192c6b7'
    prior=[]
    for p in ['rb-fp.json','cord-fp.json','rq-fp.json','korie-fp.json']:
        prior+=json.loads((prev/p).read_text())
    prior+=json.loads((prev.parent/'receipt-m18-private/sroie-fp.json').read_text())
    cross_sellers={r['seller'] for r in m18.sroie_rows(prev.parent/'receipt-sroie-private') if r['seller']}
    rb=m18.rb_rows(prev.parent/'receipt-receiptbench-private',prev.parent/'receipt-m6-data',prev.parent/'receipt-m4-data',prev.parent/'receipt-m7-data')
    cross_sellers.update(x for r in rb for x in r[1])
    # Prior cross-image fingerprints and label matches; conservative new
    # within-sample components by normalized company and approximate image.
    meta=[];audit=C.Counter()
    for im,e,l,anns in chosen:
        name=im['file_name'];raw=verified(root/'images'/name,e);label=json.loads(verified(root/'labels'/(Path(name).stem+'.json'),l))
        gold=dict(company=mb(label.get('company','')) or None,total_amount=money(label.get('total_amount')))
        fp=[name,*m15.hash_image(raw)]
        bad=fp[2] is None or src.CONTACT.search(str(label)) is not None
        cf=any(fp[1]==p[1] or m15.close(fp,p) for p in prior)
        cs=gold['company'] and gold['company'] in cross_sellers
        audit['cross_fingerprint']+=cf;audit['cross_label']+=bool(cs);audit['label_privacy_or_decode']+=bad
        meta.append((im,gold,fp,anns,bad or cf or bool(cs)))
    par=list(range(len(meta)))
    def r(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    for i,a in enumerate(meta):
        for j,b in enumerate(meta[:i]):
            if (a[1]['company'] and a[1]['company']==b[1]['company']) or a[2][1]==b[2][1] or m15.close(a[2],b[2]):par[r(i)]=r(j)
    group=C.defaultdict(list)
    for i,m in enumerate(meta):group[r(i)].append(m)
    cache=root/'observations.jsonl';seen={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            x=json.loads(line);seen[x['key']]=x
    data=[]
    for g in group.values():
        if any(m[4] for m in g):audit['quarantined_component_rows']+=len(g);continue
        im,gold,fp,anns,_=g[0];name=im['file_name'];key=m6.H(name)
        if key not in seen:
            with Image.open(root/'images'/name) as orig:
                if orig.size!=(im['width'],im['height']):audit['shape_mismatch']+=1;continue
                box={}
                for a in anns:
                    if a['category_id'] not in (0,8):continue
                    x,y,w,h=a['bbox'];box['company' if a['category_id']==0 else 'total_amount']=(x,y,x+w,y+h)
                assert set(box)==set(F)
                views,fields=acquire(orig.convert('RGB'),tess,box)
            privacy=any(src.CONTACT.search(' '.join(w['text'] for w in v['words'])) for vv in views.values() for v in vv.values())
            seen[key]=dict(key=key,gold=gold,views=views,fields=fields,privacy=privacy)
            with cache.open('a') as f:f.write(m6.canon(seen[key])+'\n')
            if len(seen)%4==0:print('OCR',len(seen),file=sys.stderr,flush=True)
        x=seen[key];assert x['gold']==gold
        if x['privacy']:audit['ocr_privacy_pattern']+=1;continue
        data.append(x)
    return dict(seal=seal,audit=dict(audit,components=len(group),scored=len(data)),**evaluate(data))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,sort_keys=True))
