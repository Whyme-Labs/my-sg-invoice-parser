"""Retrospective diagnostic: separate within-title ranking from null gate."""
import collections as C,json,math,sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import m27,m26,m25
def fit_pair(rows,lex):
    family_counts=C.Counter(f for f,raw,g in rows if g["Brand"])
    diffs=[];weights=[];ys=[];fitrows=0;reached=0
    for fam,raw,g in rows:
        if not g["Brand"]:continue
        cs=m27.brand_candidates(raw);pos=[c for c in cs if c.value in g["Brand"]]
        if not pos:continue
        reached+=1
        neg=[c for c in cs if c.value not in g["Brand"]]
        if not neg:continue
        fitrows+=1
        # Hard negatives include boundary variants sharing a token; choose
        # others deterministically from title context, never target data.
        p=pos[0]
        pi=m27.features(raw,p,lex);pt=set(m27.tok(p.raw))
        hard=sorted(neg,key=lambda c:(-len(pt&set(m27.tok(c.raw))),abs(c.a-p.a)+abs(c.b-p.b),c.a,c.b))[:16]
        rest=sorted((c for c in neg if c not in hard),key=lambda c:m25.dg([raw,c.a,c.b]))[:16]
        for n in hard+rest:
            ni=m27.features(raw,n,lex);d={k:float(pi.get(k,0))-float(ni.get(k,0)) for k in pi.keys()|ni.keys()}
            diffs.extend([d,{k:-v for k,v in d.items()}]);ys.extend([1,0]);weights.extend([1/(family_counts[fam]*len(hard+rest))]*2)
    v=DictVectorizer(sparse=False);x=v.fit_transform(diffs)
    clf=LogisticRegression(C=6,max_iter=1000,random_state=271,fit_intercept=False).fit(x,ys,sample_weight=weights)
    return (v,clf,lex),{"fitrows":fitrows,"positive_reach":reached,"pairs":len(ys)//2,"families":len(family_counts)}
def choose(raw,m,cs):
    if not cs:return None
    v,clf,lex=m
    X=v.transform([m27.features(raw,c,lex) for c in cs]);s=clf.decision_function(X)
    return cs[int(np.argmax(s))]
def score(rows,shape,lex):
    met={k:C.Counter() for k in ("pair_shape","pair_lex","first_word")};groups=C.defaultdict(C.Counter)
    for family,raw,g in rows:
        gold=g["Brand"];cs=m27.brand_candidates(raw)
        preds={"first_word":m26.baseline(raw,"naive")["Brand"]}
        for k,m in (("pair_shape",shape),("pair_lex",lex)):
            c=choose(raw,m,cs);preds[k]=c.value if c else None
        for k,v in preds.items():
            ok=(v in gold) if v is not None else not gold
            z=met[k];z["n"]+=1;z["positive"]+=bool(gold);z["pred"]+=v is not None;z["tp"]+=bool(ok and v is not None);z["wrong"]+=bool(v is not None and not ok);z["exact"]+=ok
            groups[family][k]+=ok
        groups[family]["n"]+=1
    arr=np.array([[z["pair_lex"]-z["pair_shape"],z["pair_lex"]-z["first_word"],z["n"]] for _,z in sorted(groups.items())]);boot={}
    if len(arr):
        ix=np.random.default_rng(271).integers(0,len(arr),(1000,len(arr)));den=arr[ix,2].sum(1)
        for j,k in enumerate(("lex_vs_shape","lex_vs_first")):
            d=arr[ix,j].sum(1)/den;boot[k]={"delta":float(arr[:,j].sum()/arr[:,2].sum()),"lo":float(np.quantile(d,.025)),"hi":float(np.quantile(d,.975))}
    return {"rows":len(rows),"families":len(groups),"results":{k:{**dict(z),"f1":2*z["tp"]/max(1,z["pred"]+z["positive"]),"precision":z["tp"]/max(1,z["pred"]),"recall":z["tp"]/max(1,z["positive"])} for k,z in met.items()},"bootstrap_exact":boot}
def run(uroot,extroot,wroot,croot):
    sp,audit=m27.usda(uroot);train=m27.gen(sp["train"],"train");shape,fs=fit_pair(train,None);lex,fl=fit_pair(train,m27.lexicon(sp["train"]))
    tb={m27.identity(b) for _,rs in sp["train"] for b,_,_,_ in rs}
    out={"fit_shape":fs,"fit_lex":fl,"note":"Retrospective forced ranking diagnostic, no null decision or production authority. Same external cohort exposed by initial M27; no fit on it."}
    for split in ("cal","test"):out["synthetic_"+split]=score(m27.gen(sp[split],split),shape,lex)
    for name in ("oa-mine","ae-110k"):
        a,b,_=m27.load_external(extroot,name,tb);out[name]=score(a,shape,lex);out[name+"_unseen_fit_brand"]=score(b,shape,lex)
    w,_=m26.wdc(wroot);w=[x for x in w if "Brand" in x[2]];c,_,_=m26.coru(croot)
    out["prior_WDC"]=score(w,shape,lex);out["prior_CORU"]=score(c,shape,lex)
    return out
if __name__=="__main__":print(json.dumps(run(*map(Path,sys.argv[1:5])),sort_keys=True,indent=2))
