"""Retrospective original-vs-field image acquisition; no annotation boxes."""
import json,collections as C,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps
import m6,m15,m20,receiptbench_intake as src
from intake20 import get
from intake22 import select
from m22 import acquire,pools
def main(root,prev,cache):
    _,_,chosen,_=select(root,prev)
    stored={x['key']:x for l in (cache/'observations.jsonl').read_text().splitlines() if not (x:=json.loads(l))['privacy']}
    orig={Path(x['path']).stem:x for x in json.loads((root/'image-tree.json').read_text())['tree'] if x['type']=='blob'}
    rr=[]
    for im,e,l,a in chosen:
        key=m6.H(im['file_name'])
        if key not in stored:continue
        k=orig[Path(im['file_name']).stem]
        if k['size']<=5_000_000:rr.append((key,k,e['sha']==k['sha']))
    def task(row):
        _,k,_=row;get(cache,k,'Original Image/',Path('original')/k['path'])
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(task,rr))
    cp=cache/'original-observations.jsonl';seen={}
    if cp.exists():
        for l in cp.read_text().splitlines():
            x=json.loads(l);seen[x['key']]=x
    result={k:{f:C.Counter() for f in m20.F} for k in ('field_base','original_base','original_rectified')}
    c=C.Counter();geo=C.Counter()
    for key,k,same in rr:
        c['selected']+=1;c['same_blob']+=same
        if key not in seen:
            with Image.open(cache/'original'/k['path']) as im:
                if im.width*im.height>60_000_000:c['size_reject']+=1;continue
                try:before,after,info=acquire(ImageOps.exif_transpose(im).convert('RGB'),root/'tessdata')
                except (ValueError,OSError):c['geometry_failure']+=1;continue
            privacy=any(src.CONTACT.search(' '.join(w['text'] for w in v['words'])) for vv in (before,after) for v in vv.values())
            seen[key]=dict(key=key,base=before,rectified=after,geometry=info,privacy=bool(privacy))
            with cp.open('a') as o:o.write(m6.canon(seen[key])+'\n')
            if len(seen)%4==0:print('original OCR',len(seen),file=sys.stderr,flush=True)
        x=seen[key]
        if x['privacy']:c['privacy_exclude']+=1;continue
        c['scored']+=1
        for v in x['geometry']['applied']:geo[v]+=1
        geo['changed']+=bool(x['geometry']['applied'])
        for mode,views in [('field_base',stored[key]['base']),('original_base',x['base']),('original_rectified',x['rectified'])]:
            for f,p in pools(views).items():
                gold=stored[key]['gold'][f];pred=m15.rank(p);a=result[mode][f]
                if gold is None:continue
                a['n']+=1;a['accepted']+=pred is not None;a['correct']+=pred==gold;a['reach']+=gold in p;a['wrong']+=pred is not None and pred!=gold
    return dict(audit=dict(c),geometry=dict(geo),metrics={k:{f:dict(v,f1=2*v['correct']/max(1,v['n']+v['accepted'])) for f,v in a.items()} for k,a in result.items()},limitation='Retrospective same M22 documents, same source label and no field box transfer. Original and field bytes differ; not verified geometric correspondence, no fresh held claim or production change.')
if __name__=='__main__':print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
