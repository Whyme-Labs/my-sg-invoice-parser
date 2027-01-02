"""Blind field-region proposals, bounded original-pixel rereads. Research only."""
import collections as C,json,sys,re,math,statistics,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageOps
import m6,m15,m18,m19,m20,receiptbench_intake as src
from receipt import geometry
from intake20 import verified
from intake21 import select
COMPANY_SUFFIX=re.compile(r'(?i)\b(?:ltd|sti|şti|a[. ]*ş|ticaret|market|gıda|gida|sanayi|limited|company|mart|hotel)\b')
NOT_NAME=re.compile(r'(?i)\b(?:fatura|fiş|fis|tarih|saat|vergi|vkn|telefon|tel|kdv|toplam|tutar|belge|no|adres|mahalle|cadde|sokak|receipt|invoice|date|tax|total)\b')
def sbox(row):
    return (min(t[1] for t in row),min(t[2] for t in row),max(t[3] for t in row),max(t[4] for t in row))
def clip(box,w,h):
    a,b,c,d=box;return (max(0,math.floor(a)),max(0,math.floor(b)),min(w,math.ceil(c)),min(h,math.ceil(d)))
def area(box):return max(0,box[2]-box[0])*max(0,box[3]-box[1])
def intersect(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
    z=intersect(a,b);return z/max(1,area(a)+area(b)-z)
def expand(b,w,h,xpad=.08,ypad=.30):
    a,y,c,d=b;ww=c-a;hh=d-y;return clip((a-ww*xpad,y-hh*ypad,c+ww*xpad,d+hh*ypad),w,h)
def pixel_header(im):
    # Local contrast rejects broad shadow; connected components constrained to
    # character-like shapes, then vertically overlapping text-band grouping.
    w,h=im.size;r=min(1.,640/w,1600/h);p=ImageOps.grayscale(im).resize((max(1,round(w*r)),max(1,round(h*r))),Image.Resampling.BILINEAR)
    g=np.asarray(p,dtype=np.float32);local=ndi.uniform_filter(g,size=25)
    fg=(local-g>19)&(g<220)
    # only top 38%; source receipt may be rotated or photographed badly.
    fg[round(p.height*.38):]=False
    lab,n=ndi.label(fg);slices=ndi.find_objects(lab);bands=[]
    for yx in slices:
        if yx is None:continue
        y,x=yx;ww=x.stop-x.start;hh=y.stop-y.start
        if not (3<=hh<=p.height*.10 and 1<=ww<=p.width*.25 and 4<=ww*hh and .08<=ww/hh<=6):continue
        cy=(y.start+y.stop)/2
        if cy>p.height*.38:continue
        bands.append((cy,x.start,y.start,x.stop,y.stop,hh))
    lines=[]
    for b in sorted(bands):
        if lines and abs(b[0]-statistics.median(x[0] for x in lines[-1]))<=max(2,.45*b[5]):lines[-1].append(b)
        else:lines.append([b])
    cand=[]
    for li in lines:
        if len(li)<4:continue
        y=statistics.median(x[0] for x in li)/p.height;ht=statistics.median(x[5] for x in li)
        a=min(x[1] for x in li);b=min(x[2] for x in li);c=max(x[3] for x in li);d=max(x[4] for x in li)
        if c-a<p.width*.12 or d-b>p.height*.12:continue
        score=min(.5,ht/25)+.32*(1-y)+.1*min(1,len(li)/12)
        box=expand((a/r,b/r,c/r,d/r),w,h,.07,.35)
        cand.append((score,box,'pixel_header'))
    return sorted(cand,key=lambda x:(-x[0],x[1]))[:2]
def proposals(im,views):
    w,h=im.size;co=[];to=[]
    for key,v in views.items():
        sx=w/v['size'][0];sy=h/v['size'][1]
        for row in geometry(v['words']):
            if not row:continue
            txt=' '.join(x[0] for x in row);b=sbox(row);y=(b[1]+b[3])/2/v['size'][1]
            orig=(b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy);height=orig[3]-orig[1]
            alpha=sum(c.isalpha() for c in txt)/max(1,sum(c.isalnum() for c in txt))
            if y<=.38 and alpha>=.65 and not NOT_NAME.search(txt) and len(m20.mb(txt))>=3:
                score=.45*(1-y)+min(.22,4*height/h)+.22*bool(COMPANY_SUFFIX.search(txt))
                co.append((score,expand(orig,w,h,.10,.35),'ocr_header'))
            cue=bool(m20.TUR_TOTAL.search(txt));anti=bool(m20.TUR_ANTI.search(txt))
            if cue and not anti:
                # Prefer observed literal value after whole cue; otherwise
                # right portion of the same text band, never future label.
                idx=[j for j,x in enumerate(row) if m20.money(x[0]) is not None]
                if idx:
                    t=row[idx[-1]];ob=(t[1]*sx,t[2]*sy,t[3]*sx,t[4]*sy);p=expand(ob,w,h,.35,.40)
                else:
                    a,b0,c,d=orig;p=clip((max(a,w*.48),b0-height*.5,w,d+height*.5),w,h)
                if area(p):to.append((.75+.15*bool(idx)+.1*y,p,'total_cue'))
            elif not anti:
                idx=[j for j,x in enumerate(row) if m20.money(x[0]) is not None]
                if idx:
                    t=row[idx[-1]];ob=(t[1]*sx,t[2]*sy,t[3]*sx,t[4]*sy);p=expand(ob,w,h,.35,.40)
                    if area(p):to.append((.20+.45*y,p,'amount_candidate'))
    def dedup(a,n):
        z=[]
        for k in sorted(a,key=lambda x:(-x[0],x[1])):
            if area(k[1])>0 and not any(iou(k[1],p[1])>.5 for p in z):z.append(k)
            if len(z)==n:break
        return z
    pix=pixel_header(im)
    # Portfolio: one OCR header and one independent pixel header if distinct.
    co=dedup(co,1)
    for p in pix:
        if not any(iou(p[1],q[1])>.5 for q in co):co.append(p);break
    if not co:co=dedup(pix,2)
    return {'company':co[:2],'total_amount':dedup(to,2)}
def acquire(im,tess):
    p=m20.scaled(im);views={}
    for key,psm in zip(('block','sparse'),(6,11)):
        ws,fail,sec=m6.ocr(p,psm,'tur',tess);views[key]=dict(words=ws,size=p.size,failed=fail,seconds=sec)
    props=proposals(im,views);res={}
    for f,items in props.items():
        r=[]
        for sc,box,kind in items:
            crop=m20.scaled(im.crop(box));ww,fail,sec=m6.ocr(crop,6,'tur',tess)
            text=m20.text_of(ww);val=m20.decode_field(ww,f)
            # Same narrow contact screen on crops and full page.
            r.append(dict(box=box,source=kind,score=sc,value=val,failed=fail,seconds=sec,privacy=bool(src.CONTACT.search(text)),text_alpha=sum(c.isalpha() for c in text)/max(1,sum(c.isalnum() for c in text)),metadata=bool(NOT_NAME.search(text))))
        res[f]=r
    return views,res
def evaluate(records):
    out={m:{f:C.Counter() for f in m20.F} for m in ('full','crop','union_selective')}
    loc={f:C.Counter() for f in m20.F};paired={f:C.Counter() for f in m20.F};calls=C.Counter();by_source=C.defaultdict(C.Counter)
    for r in records:
        views=r['views'];gold=r['gold'];props=r['props']
        base={'company':m19.union_rank(views)['union'],'total_amount':m20.locale_total(views)}
        for f in m20.F:
            v0=m15.rank(base[f]);items=[x for x in props[f] if x['value'] is not None and not x['failed']]
            if f=='company':items=[x for x in items if x['text_alpha']>=.65 and not x['metadata']]
            v1=items[0]['value'] if items else None
            pool={x['value'] for x in items}|set(base[f])
            # No overwrite solely because a crop produced a different value;
            # use two agreeing crops, or fallback when base unavailable.
            agreeing=items and len(items)>1 and len({x['value'] for x in items})==1
            v2=v1 if (v0 is None or agreeing) else v0
            gt=r['boxes'][f];c=loc[f];c['n']+=1;c['proposed']+=bool(props[f]);c['calls']+=len(props[f])
            ious=[iou(x['box'],gt) for x in props[f]]
            c['top_iou_ge_25']+=bool(ious and ious[0]>=.25);c['top_iou_ge_50']+=bool(ious and ious[0]>=.5);c['any_iou_ge_25']+=any(x>=.25 for x in ious);c['any_iou_ge_50']+=any(x>=.5 for x in ious)
            c['covered_80_bounded']+=any(intersect(x['box'],gt)>=.8*area(gt) and area(x['box'])<=4*area(gt) for x in props[f])
            c['max_iou_sum']+=max(ious,default=0)
            g=gold[f]
            for x in props[f]:
                z=by_source[f+':'+x['source']];z['proposals']+=1
                overlap=iou(x['box'],gt);covered=intersect(x['box'],gt)>=.8*area(gt) and area(x['box'])<=4*area(gt)
                z['iou_ge_50']+=overlap>=.5;z['covered_80_bounded']+=covered
                z['raw_crop_correct']+=g is not None and x['value']==g
                z['correct_when_covered']+=covered and g is not None and x['value']==g
            if g is None:continue
            for name,v,ps in [('full',v0,set(base[f])),('crop',v1,{x['value'] for x in items}),('union_selective',v2,pool)]:
                d=out[name][f];d['n']+=1;d['accepted']+=v is not None;d['correct']+=v==g;d['wrong']+=v is not None and v!=g;d['reach']+=g in ps
            a=paired[f];a['crop_rescue']+=v0!=g and v1==g;a['crop_regression']+=v0==g and v1!=g;a['union_rescue']+=v0!=g and v2==g;a['union_regression']+=v0==g and v2!=g
            a['new_reachable']+=g not in base[f] and g in pool
        calls['full_calls']+=len(views);calls['full_fail']+=sum(x['failed'] for x in views.values());calls['full_seconds']+=sum(x['seconds'] for x in views.values())
        crop=[x for v in props.values() for x in v];calls['crop_calls']+=len(crop);calls['crop_fail']+=sum(x['failed'] for x in crop);calls['crop_seconds']+=sum(x['seconds'] for x in crop)
    return dict(metrics={m:{f:dict(c,f1=2*c['correct']/max(1,c['n']+c['accepted'])) for f,c in fs.items()} for m,fs in out.items()},localization={f:dict(c,mean_max_iou=c['max_iou_sum']/max(1,c['n'])) for f,c in loc.items()},paired={f:dict(c) for f,c in paired.items()},sources={k:dict(v) for k,v in by_source.items()},calls=dict(calls))
def run(root,cache,prior):
    old,chosen,seal=select(root);assert json.loads((cache/'seal.json').read_text())==seal
    fp=[];sellers=set()
    for f in ('rb-fp.json','cord-fp.json','rq-fp.json','korie-fp.json'):fp+=json.loads((prior/f).read_text())
    fp+=json.loads((prior.parent/'receipt-m18-private/sroie-fp.json').read_text())
    sellers.update(r['seller'] for r in m18.sroie_rows(prior.parent/'receipt-sroie-private') if r['seller'])
    rb=m18.rb_rows(prior.parent/'receipt-receiptbench-private',prior.parent/'receipt-m6-data',prior.parent/'receipt-m4-data',prior.parent/'receipt-m7-data')
    sellers.update(x for r in rb for x in r[1])
    for im,e,l,_ in old:
        name=im['file_name'];raw=verified(root/'images'/name,e);fp.append([name,*m15.hash_image(raw)])
        d=json.loads(verified(root/'labels'/(Path(name).stem+'.json'),l));sellers.add(m20.mb(d.get('company','')))
    meta=[];audit=C.Counter()
    for im,e,l,anns in chosen:
        name=im['file_name'];raw=verified(cache/'images'/name,e);label=json.loads(verified(cache/'labels'/(Path(name).stem+'.json'),l))
        gold=dict(company=m20.mb(label.get('company','')) or None,total_amount=m20.money(label.get('total_amount')))
        f=[name,*m15.hash_image(raw)]
        bad=f[2] is None or src.CONTACT.search(str(label)) is not None
        cf=any(f[1]==p[1] or m15.close(f,p) for p in fp)
        cs=bool(gold['company'] and gold['company'] in sellers)
        audit['cross_fingerprint']+=cf;audit['cross_label']+=cs;audit['label_privacy_or_decode']+=bad
        meta.append((im,gold,f,anns,bad or cf or cs))
    par=list(range(len(meta)))
    def r(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    for i,a in enumerate(meta):
        for j,b in enumerate(meta[:i]):
            if (a[1]['company'] and a[1]['company']==b[1]['company']) or a[2][1]==b[2][1] or m15.close(a[2],b[2]):par[r(i)]=r(j)
    group=C.defaultdict(list)
    for i,m in enumerate(meta):group[r(i)].append(m)
    file=cache/'observations.jsonl';seen={}
    if file.exists():
        for l in file.read_text().splitlines():
            x=json.loads(l);seen[x['key']]=x
    data=[]
    for g in group.values():
        if any(m[4] for m in g):audit['quarantined_component_rows']+=len(g);continue
        im,gold,fp,anns,_=g[0];name=im['file_name'];key=m6.H(name)
        if key not in seen:
            with Image.open(cache/'images'/name) as orig:
                if orig.size!=(im['width'],im['height']):audit['shape_mismatch']+=1;continue
                # Gold box never passed into blind acquisition.
                views,props=acquire(orig.convert('RGB'),root/'tessdata')
                boxes={}
                for a in anns:
                    if a['category_id'] not in (0,8):continue
                    x,y,w,h=a['bbox'];boxes['company' if a['category_id']==0 else 'total_amount']=(x,y,x+w,y+h)
                assert set(boxes)==set(m20.F)
            privacy=any(src.CONTACT.search(' '.join(w['text'] for w in v['words'])) for v in views.values()) or any(x['privacy'] for pp in props.values() for x in pp)
            seen[key]=dict(key=key,gold=gold,boxes=boxes,views=views,props=props,privacy=bool(privacy))
            with file.open('a') as o:o.write(m6.canon(seen[key])+'\n')
            if len(seen)%4==0:print('OCR',len(seen),file=sys.stderr,flush=True)
        x=seen[key];assert x['gold']==gold
        if x['privacy']:audit['ocr_privacy_pattern']+=1;continue
        data.append(x)
    return dict(seal=seal,audit=dict(audit,components=len(group),scored=len(data)),**evaluate(data))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])),indent=2,sort_keys=True))
