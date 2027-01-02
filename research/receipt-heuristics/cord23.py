"""Retrospective CORD recognition transfer; M11 exposed cohort, no raw records exported."""
import collections as C,json,sys,statistics as S,io
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
import m23,m11,m6
from receiptbench_intake import CONTACT

def run(root,old,new,m11private):
    rows,seal=m11.freeze(old,new)
    assert seal==json.loads((m11private/'seal.json').read_text())
    chosen=sorted(rows,key=lambda r:m23.dg(['m23-cord-retrospective',r['key']]))[:16]
    selected={r['file']+':'+str(r['index']):r for r in chosen}
    cache=root/'cord-obs.jsonl'
    done={x['key']:x for x in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
    for file in sorted({r['file'] for r in chosen}):
        offset=0
        for batch in pq.ParquetFile(new/file).iter_batches(batch_size=4,columns=['image']):
            for j,x in enumerate(batch.to_pylist()):
                r=selected.get(file+':'+str(offset+j))
                if r is None or r['key'] in done:continue
                im=m6.base_image(Image.open(io.BytesIO(x['image']['bytes'])))
                gold=[dict(text=x['text'],x0=x['box'][0]*im.width,y0=x['box'][1]*im.height,x1=x['box'][2]*im.width,y1=x['box'][3]*im.height) for x in r['reference_boxes']]
                obs={k:m23.ocr(im,v) for k,v in [('fast',m23.FAST),('best',root/'best')]}
                privacy=bool(CONTACT.search(' '.join(x['text'] for x in gold))) or any(CONTACT.search(' '.join(x['text'] for x in v['words'])) for v in obs.values())
                result=dict(key=r['key'],privacy=privacy,failed={k:v['failed'] for k,v in obs.items()},times={k:v['seconds'] for k,v in obs.items()})
                if not privacy:
                    # CORD valid_line is not full receipt transcription; use annotated token recall only.
                    ss={k:m23.score(gold,v['words'],'US',-1) for k,v in obs.items()}
                    metrics={k:{z:v.get(z,0) for z in ('gold','chars','edits','located','exact','bag_exact')} for k,v in ss.items()}
                    result['scores']=metrics
                    # Same numerical parsing as prior receipt work; diagnostic candidate recall, never a new KIE score.
                    total=r['target']['total_price']
                    result['total_known']=total is not None
                    result['total_reachable']={k:bool(total is not None and any(m6.qmoney(t['text'])==total for t in v['words'])) for k,v in obs.items()}
                with cache.open('a') as h:h.write(m23.canon(result)+'\n')
                done[r['key']]=result
            offset+=batch.num_rows
    assert len(done)==len(chosen)
    kept=[v for v in done.values() if not v['privacy']]
    out={}
    for k in ('fast','best'):
        c=C.Counter()
        for r in kept:c.update(r['scores'][k])
        out[k]=dict(c,spatial_word_accuracy=c['exact']/max(1,c['gold']),spatial_char_error=c['edits']/max(1,c['chars']),bag_word_recall=c['bag_exact']/max(1,c['gold']),total_reachable=sum(r['total_reachable'][k] for r in kept),mean_seconds=S.mean(r['times'][k] for r in kept),failures=sum(r['failed'][k] for r in kept))
    return dict(prior_seal=seal['test'],selected=16,selection=m23.dg([r['key'] for r in chosen]),scored=len(kept),privacy_excluded=16-len(kept),total_known=sum(v['total_known'] for v in kept),metrics=out,limitations='Prior exposed CORD M11 families, retrospective recognition-only transfer diagnostic. Gold valid-line words do not transcribe every printed token; extra OCR is not penalized. Narrow contact screening local; no raw text or images exported. Total is candidate availability, not KIE accuracy.')
if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
