"""Read CORD-v2 annotation columns only. Labels are not model features."""
import sys,json,glob,hashlib,collections,re
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.stats import beta
from receipt import *
SHA={'train':'da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc','validation':'0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15','test':'51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7'}
def extract(g,split):
    size=g['meta']['image_size'];word=[]
    # Flatten individual boxes, deliberately discard annotated line/group/key info.
    for l in g['valid_line']:
        for w in l['words']:
            q=w['quad'];x=[q[f'x{i}'] for i in (1,2,3,4)];y=[q[f'y{i}'] for i in (1,2,3,4)]
            word.append(dict(text=w['text'],x1=min(x),x2=max(x),y1=min(y),y2=max(y)))
    target={}
    for field in FIELDS:
        block=g['gt_parse'].get('sub_total',{}) if field in ('subtotal_price','tax_price') else g['gt_parse'].get('total',{})
        target[field]=amount(block.get(field,'')) if isinstance(block,dict) and isinstance(block.get(field,''),str) else None
    sig='|'.join(' '.join(t[0] for t in row) for row in geometry(word))
    template=re.sub(r'\d+','D',sig)
    return {'split':split,'cs':candidates(word,(size['width'],size['height'])),'target':target,'sig':hashlib.sha256(sig.encode()).hexdigest(),'template':hashlib.sha256(template.encode()).hexdigest()}
def data(path):
    rows=[]
    for split,expected in SHA.items():
        file=next(path.glob(split+'*.parquet'))
        h=hashlib.sha256()
        with file.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        assert h.hexdigest()==expected,(split,h.hexdigest())
        for x in pq.read_table(file,columns=['ground_truth']).to_pylist():
            rows.append(extract(json.loads(x['ground_truth']),split))
    cross=set()
    for key in ('sig','template'):
        g=defaultdict(list)
        for i,r in enumerate(rows):g[r[key]].append(i)
        for ids in g.values():
            if len({rows[i]['split'] for i in ids})>1:cross.update(ids)
    return {s:[r for i,r in enumerate(rows) if r['split']==s and i not in cross] for s in SHA},len(cross)
def fit(train,rich,field):
    x=[];y=[]
    for r in train:
        for c in r['cs']:
            x.append(features(c,r['cs'],rich));y.append(int(r['target'][field] is not None and c['value']==r['target'][field]))
    vec=DictVectorizer();X=vec.fit_transform(x);model=LogisticRegression(C=1,class_weight='balanced',max_iter=500,random_state=17).fit(X,y)
    return vec,model,len(y),sum(y)
def score(model,rows,rich):
    vec,clf,*_=model
    res=[]
    for r in rows:
        cs=r['cs']
        if not cs:res.append((None,0.));continue
        p=clf.predict_proba(vec.transform([features(c,cs,rich) for c in cs]))[:,1]
        i=int(np.argmax(p));res.append((cs[i]['value'],float(p[i])))
    return res
def metrics(rows,preds,threshold,field):
    c=collections.Counter()
    for r,(v,p) in zip(rows,preds):
        target=r['target'][field]
        c['present']+=target is not None
        c['candidate_reachable']+=target is not None and target in {x['value'] for x in r['cs']}
        pred=v if p>=threshold else None
        c['accepted']+=pred is not None
        c['correct']+=pred is not None and pred==target
        c['wrong']+=pred is not None and pred!=target
        c['missing']+=target is not None and pred is None
    n=c['accepted'];err=c['wrong']
    return {**c,'precision':c['correct']/max(1,n),'recall':c['correct']/max(1,c['present']),'f1':2*c['correct']/max(1,n+c['present']),'error_upper95':float(beta.ppf(.95,err+1,n-err)) if err<n else 1.}
def main(path):
    rows,quarantine=data(path)
    print('split', {k:len(v) for k,v in rows.items()},'quarantine',quarantine,file=sys.stderr)
    allres={}
    for field in FIELDS:
        tr,dev,te=rows['train'],rows['validation'],rows['test']
        b=[(baseline(r['cs'],field),1) for r in te]
        allres[field]={'handwritten':metrics(te,b,.5,field)}
        for rich in (False,True):
            m=fit(tr,rich,field);ds=score(m,dev,rich)
            grid={str(t):metrics(dev,ds,t,field) for t in (0.,.4,.5,.6,.7,.8,.9,.95,.98)}
            chosen=max(grid,key=lambda t:(grid[t]['f1'],float(t)))
            ts=score(m,te,rich)
            allres[field]['structural' if rich else 'lexical']={'selected':float(chosen),'train_pairs':m[2],'train_positive':m[3],'features':len(m[0].feature_names_),'dev':grid[chosen],'test':metrics(te,ts,float(chosen),field)}
    return dict(source_pin='7f0115a4b758a71d6473b8d085751692da2fef98',hashes=SHA,splits={k:len(v) for k,v in rows.items()},quarantined=quarantine,results=allres)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),sort_keys=True,indent=2))
