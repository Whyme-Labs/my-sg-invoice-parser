"""Reproduce M20 metadata seal, choose a distinct new test cohort."""
import json,hashlib,collections as C,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from intake20 import load,get,verified,PIN
SEED='receipt-turkish-m21-2027-01-02'
def select(root):
    previous,seal=load(root)
    assert json.loads((root/'seal.json').read_text())==json.loads(json.dumps(seal))
    excluded={r[0]['file_name'] for r in previous};assert len(excluded)==48
    fields={x['path']:x for x in json.loads((root/'field-tree.json').read_text())['tree'] if x['type']=='blob'}
    labels={Path(x['path']).stem:x for x in json.loads((root/'label-tree.json').read_text())['tree'] if x['type']=='blob'}
    train={x['sha'] for k,x in fields.items() if k.startswith('images/train/')}
    test=json.loads(verified(root/'test.json',fields['images/test.json']))
    ann=C.defaultdict(list)
    for x in test['annotations']:ann[x['image_id']].append(x)
    eligible=[]
    for im in test['images']:
        name=im['file_name'];e=fields['images/test/'+name];c=C.Counter(x['category_id'] for x in ann[im['id']])
        if e['sha'] in train or e['size']>3_000_000 or c[0]!=1 or c[8]!=1 or name in excluded:continue
        eligible.append((im,e,labels[Path(name).stem],ann[im['id']]))
    assert len(eligible)==139
    eligible.sort(key=lambda x:hashlib.sha256((SEED+x[0]['file_name']).encode()).hexdigest());chosen=eligible[:44]
    new=dict(pin=PIN,previous=seal['selection'],excluded=48,eligible=139,selected=len(chosen),remaining=len(eligible)-len(chosen),selection=hashlib.sha256(json.dumps([r[0]['file_name'] for r in chosen]).encode()).hexdigest())
    return previous,chosen,new
def fetch(root,cache):
    _,chosen,seal=select(root);p=cache/'seal.json'
    if p.exists():assert json.loads(p.read_text())==seal
    else:p.write_text(json.dumps(seal,sort_keys=True))
    def task(r):
        im,e,l,_=r;get(cache,e,'Receipt Field Dataset/',Path('images')/im['file_name']);get(cache,l,'Infromation Extraction Json/',Path('labels')/(Path(im['file_name']).stem+'.json'))
        return True
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(task,chosen),1):
            if i%8==0:print('verified',i,file=sys.stderr,flush=True)
    print(json.dumps(seal,indent=2))
if __name__=='__main__':fetch(Path(sys.argv[1]),Path(sys.argv[2]))
