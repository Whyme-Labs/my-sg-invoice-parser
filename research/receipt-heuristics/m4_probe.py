"""Post-hoc development-only OCR candidate recovery probe; no threshold tuning."""
from m4 import load
from m3 import repairs
import sroie as s
from receipt import candidates, amount
from pathlib import Path
from io import BytesIO
import pyarrow.parquet as pq
from PIL import Image
import json,sys,collections as C, re, subprocess

def run(data):
    _,sample,files,seal=load(data);rows=sample['validation'][:16];idx={r['index']:r for r in rows}
    out=C.Counter();nt=0;offset=0
    for batch in pq.ParquetFile(files['validation']).iter_batches(batch_size=4,columns=['image']):
        for i,x in enumerate(batch.to_pylist()):
            r=idx.get(offset+i)
            if not r:continue
            nt+=1
            with Image.open(BytesIO(x['image']['bytes'])) as im:
                im=im.convert('RGB')
                try:w=s.ocr(im,6)
                except (subprocess.SubprocessError,ValueError):w=[];out['fail_6']+=1
                try:w11=s.ocr(im,11)
                except (subprocess.SubprocessError,ValueError):w11=[];out['fail_11']+=1
                a={c['value'] for c in candidates(w,im.size)}
                z={c['value'] for c in candidates(w11,im.size)}
                p={x['candidate']['value'] for x in repairs(w,im.size)}
                out['raw_words']+=len(w);out['digit_words']+=sum(bool(re.search(r'\d',t['text'])) for t in w)
                out['unparseable_digit_words']+=sum(bool(re.search(r'\d',t['text'])) and amount(t['text']) is None for t in w)
                out['primary_candidates']+=len(a);out['repair_candidates']+=len(p-a);out['sparse_candidates']+=len(z-a)
                for g in r['target'].values():
                    if g is None:continue
                    out['present']+=1;out['primary']+=g in a;out['repair_union']+=g in a|p;out['sparse_union']+=g in a|z;out['all_union']+=g in a|p|z
        offset+=batch.num_rows
    assert nt==16
    return dict(out,dev_rows=nt,seal=seal['selected']['validation'],selection='first 16 frozen dev hash-order; post-hoc only')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,indent=2))
