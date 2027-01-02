"""Matched Turkish OCR before/after blind geometry, research-only."""
import collections as C,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import m6,m15,m18,m19,m20,receiptbench_intake as src
from intake20 import verified
from intake22 import select
from rectify22 import rectify,map_words
def observe(im,tess,T,source_size):
    p=m20.scaled(im);M=np.asarray(T)@np.diag([im.width/p.width,im.height/p.height,1.]);views={}
    for k,psm in zip(('block','sparse'),(6,11)):
        w,fail,sec=m6.ocr(p,psm,'tur',tess)
        views[k]=dict(words=w,size=p.size,failed=fail,seconds=sec,source_words=map_words(w,M,source_size))
    return views
def acquire(im,tess):
    before=observe(im,tess,np.eye(3),im.size)
    z,info=rectify(im)
    after=observe(z,tess,info['map'],im.size) if info['applied'] else before
    return before,after,info
def pools(v):
    return {'company':m19.union_rank(v)['union'],'total_amount':m20.locale_total(v)}
def evaluate(rows):
    out={k:{f:C.Counter() for f in m20.F} for k in ('base','rectified','union_preserve')};pair={f:C.Counter() for f in m20.F};roi={k:{f:C.Counter() for f in m20.F} for k in ('base','rectified')};calls=C.Counter();geo=C.Counter()
    for r in rows:
        info=r['geometry'];applied=bool(info['applied'])
        geo['changed']+=applied;geo['unchanged']+=not applied
        for k in info['applied']:geo[k]+=1
        geo['quad:'+info['quad_reason']]+=1;geo['deskew:'+info['deskew_reason']]+=1
        b=pools(r['base']);a=pools(r['rectified'])
        for f in m20.F:
            g=r['gold'][f]
            if g is None:continue
            v0=m15.rank(b[f]);v1=m15.rank(a[f]);v2=v0 if v0 is not None else v1
            for k,v,p in [('base',v0,b[f]),('rectified',v1,a[f]),('union_preserve',v2,set(b[f])|set(a[f]))]:
                c=out[k][f];c['n']+=1;c['reach']+=g in p;c['accepted']+=v is not None;c['correct']+=v==g;c['wrong']+=v is not None and v!=g
                if applied:c['changed_n']+=1;c['changed_correct']+=v==g
            c=pair[f];c['rescues']+=v0!=g and v1==g;c['regressions']+=v0==g and v1!=g;c['new_reach']+=g not in b[f] and g in a[f];c['lost_reach']+=g in b[f] and g not in a[f];c['union_rescue']+=v0!=g and v2==g
            for k in ('base','rectified'):
                # Diagnostic only: reproject word bounding envelopes into
                # source annotation coordinate frame. No oracle used in ranking.
                q=[m20.decode_field(m20.in_box(v['source_words'],r['boxes'][f]),f) for v in r[k].values()]
                v=q[0] if q and None not in q and len(set(q))==1 else None
                c=roi[k][f];c['n']+=1;c['any_local_correct']+=g in q;c['agreement_correct']+=v==g;c['any_local_emitted']+=any(x is not None for x in q)
        calls['base_calls']+=len(r['base']);calls['base_fail']+=sum(v['failed'] for v in r['base'].values());calls['base_seconds']+=sum(v['seconds'] for v in r['base'].values())
        if applied:calls['extra_calls']+=len(r['rectified']);calls['extra_fail']+=sum(v['failed'] for v in r['rectified'].values());calls['extra_seconds']+=sum(v['seconds'] for v in r['rectified'].values())
    return dict(metrics={k:{f:dict(c,f1=2*c['correct']/max(1,c['n']+c['accepted'])) for f,c in v.items()} for k,v in out.items()},paired={f:dict(c) for f,c in pair.items()},source_box_diagnostic={k:{f:dict(c) for f,c in v.items()} for k,v in roi.items()},geometry=dict(geo),calls=dict(calls))
def run(root,prev,cache,prior):
    old,old2,chosen,seal=select(root,prev);assert json.loads((cache/'seal.json').read_text())==seal
    assert hashlib.sha256((root/'tessdata/tur.traineddata').read_bytes()).hexdigest()=='7393381111e1152420fc4092cb44eef4237580d21b92bf30d7d221aad192c6b7'
    fp=[];sellers=set()
    for f in ('rb-fp.json','cord-fp.json','rq-fp.json','korie-fp.json'):fp+=json.loads((prior/f).read_text())
    fp+=json.loads((prior.parent/'receipt-m18-private/sroie-fp.json').read_text())
    sellers.update(r['seller'] for r in m18.sroie_rows(prior.parent/'receipt-sroie-private') if r['seller'])
    rb=m18.rb_rows(prior.parent/'receipt-receiptbench-private',prior.parent/'receipt-m6-data',prior.parent/'receipt-m4-data',prior.parent/'receipt-m7-data')
    sellers.update(x for r in rb for x in r[1])
    for folder,rr in ((root,old),(prev,old2)):
        for im,e,l,_ in rr:
            name=im['file_name'];raw=verified(folder/'images'/name,e);fp.append([name,*m15.hash_image(raw)])
            d=json.loads(verified(folder/'labels'/(Path(name).stem+'.json'),l));sellers.add(m20.mb(d.get('company','')))
    meta=[];audit=C.Counter()
    for im,e,l,anns in chosen:
        name=im['file_name'];raw=verified(cache/'images'/name,e);label=json.loads(verified(cache/'labels'/(Path(name).stem+'.json'),l))
        gold=dict(company=m20.mb(label.get('company','')) or None,total_amount=m20.money(label.get('total_amount')))
        f=[name,*m15.hash_image(raw)]
        bad=f[2] is None or src.CONTACT.search(str(label)) is not None
        cf=any(f[1]==p[1] or m15.close(f,p) for p in fp);cs=bool(gold['company'] and gold['company'] in sellers)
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
                # No source label box or value used by geometry/OCR.
                before,after,geo=acquire(orig.convert('RGB'),root/'tessdata')
                boxes={}
                for a in anns:
                    if a['category_id'] not in (0,8):continue
                    x,y,w,h=a['bbox'];boxes['company' if a['category_id']==0 else 'total_amount']=(x,y,x+w,y+h)
                assert set(boxes)==set(m20.F)
            privacy=any(src.CONTACT.search(' '.join(w['text'] for w in v['words'])) for vv in (before,after) for v in vv.values())
            seen[key]=dict(key=key,gold=gold,boxes=boxes,base=before,rectified=after,geometry=geo,privacy=bool(privacy))
            with file.open('a') as o:o.write(m6.canon(seen[key])+'\n')
            if len(seen)%4==0:print('OCR',len(seen),file=sys.stderr,flush=True)
        x=seen[key];assert x['gold']==gold
        if x['privacy']:audit['ocr_privacy_pattern']+=1;continue
        data.append(x)
    return dict(seal=seal,audit=dict(audit,components=len(group),scored=len(data)),**evaluate(data))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
