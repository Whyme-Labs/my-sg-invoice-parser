"""Public, pinned Turkish dataset intake. Local caches only; no raw export."""
import hashlib,json,collections as C,sys,math,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
PIN='f88a3cbf8c04be5e86460b7f19c5e11fa14df305'
SEED='receipt-turkish-m20-2027-01-02'
def blobsha(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def verified(path,entry):
    b=path.read_bytes();assert len(b)==entry['size'] and blobsha(b)==entry['sha'];return b
def get(root,entry,prefix,dest):
    p=root/dest
    if not p.exists():
        p.parent.mkdir(exist_ok=True,parents=True)
        url='https://raw.githubusercontent.com/SCU-CENG/Receipt-Dataset/'+PIN+'/'+quote(prefix+entry['path'],safe='/')
        tmp=p.with_suffix(p.suffix+'.partial')
        subprocess.run(['curl','-Lf','--max-time','35','--retry','1','--max-filesize',str(max(entry['size']+1,1024)),url,'-o',str(tmp)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
        verified(tmp,entry);tmp.rename(p)
    return verified(p,entry)
def load(root):
    fields={x['path']:x for x in json.loads((root/'field-tree.json').read_text())['tree'] if x['type']=='blob'}
    labels={Path(x['path']).stem:x for x in json.loads((root/'label-tree.json').read_text())['tree'] if x['type']=='blob'}
    originals={Path(x['path']).stem:x for x in json.loads((root/'image-tree.json').read_text())['tree'] if x['type']=='blob'}
    audit={};docs={};blobs={}
    for split in ('train','test'):
        doc=json.loads(verified(root/(split+'.json'),fields['images/'+split+'.json']));docs[split]=doc
        im={x['id']:x for x in doc['images']};files={x['file_name'] for x in doc['images']};assert len(im)==len(files)==len(doc['images'])
        entries={k.split('/')[-1]:x for k,x in fields.items() if k.startswith('images/'+split+'/')};assert set(entries)==files
        assert {Path(k).stem for k in files}<=set(labels)&set(originals)
        blobs[split]={x['sha'] for x in entries.values()}
        cnt=C.Counter()
        for x in doc['annotations']:
            a,b,w,h=x['bbox'];r=im[x['image_id']];seg=[v for p in x['segmentation'] for v in p]
            xs=seg[::2];ys=seg[1::2]
            assert max(abs(j-k) for j,k in zip(x['bbox'],[min(xs),min(ys),max(xs)-min(xs),max(ys)-min(ys)]))<1
            assert w>0 and h>0 and a>=-1 and b>=-1 and a+w<=r['width']+1 and b+h<=r['height']+1
            cnt[x['category_id']]+=1
        audit[split]=dict(images=len(im),annotations=len(doc['annotations']),categories=dict(cnt),image_bytes=sum(e['size'] for e in entries.values()))
    audit['cross_split_exact_image_blobs']=len(blobs['train']&blobs['test'])
    audit['original_count']=len(originals);audit['label_count']=len(labels)
    ann=C.defaultdict(list)
    for a in docs['test']['annotations']:ann[a['image_id']].append(a)
    eligible=[]
    for r in docs['test']['images']:
        name=r['file_name'];e=fields['images/test/'+name];c=C.Counter(x['category_id'] for x in ann[r['id']])
        if e['sha'] in blobs['train'] or e['size']>3_000_000 or c[0]!=1 or c[8]!=1:continue
        eligible.append((r,e,labels[Path(name).stem],ann[r['id']]))
    # No OCR or label values until seal. Random hash order only.
    eligible.sort(key=lambda x:hashlib.sha256((SEED+x[0]['file_name']).encode()).hexdigest());chosen=eligible[:48]
    seal=dict(pin=PIN,eligible=len(eligible),selected=len(chosen),selection=hashlib.sha256(json.dumps([r[0]['file_name'] for r in chosen]).encode()).hexdigest(),audit=audit)
    return chosen,seal
def fetch(root):
    chosen,seal=load(root);p=root/'seal.json'
    if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(seal))
    else:p.write_text(json.dumps(seal,sort_keys=True))
    def task(r):
        im,e,l,_=r;get(root,e,'Receipt Field Dataset/',Path('images')/im['file_name'])
        get(root,l,'Infromation Extraction Json/',Path('labels')/(Path(im['file_name']).stem+'.json'))
        return True
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,_ in enumerate(pool.map(task,chosen),1):
            if i%8==0:print('verified images + labels',i,file=sys.stderr,flush=True)
    print(json.dumps(seal,indent=2))
if __name__=='__main__':fetch(Path(sys.argv[1]))
