"""Paired numeric-template-group bootstrap on the exact-name cohort."""
import json,sys,collections as C
from pathlib import Path
import numpy as np
from m25 import *
def compute(root):
    rows,_,seal=source_split(load(root));groups=C.defaultdict(list)
    for r in rows:groups[masked(r["Item_Name"])].append(r)
    keys=sorted(groups);modes=("naive","role","role_default","strict")
    # Count field TP/FP/FN once per independently evaluated row and group.
    x=np.zeros((len(keys),len(modes),len(FIELDS),3),dtype=np.int64)
    for i,k in enumerate(keys):
        for r in groups[k]:
            for j,mode in enumerate(modes):
                raw=r["Item_Name"];a=detect(raw,mode)
                for f,field in enumerate(FIELDS):
                    g=canonical(field,r[field]);p=canonical(field,a[field].value) if a[field] else None
                    x[i,j,f]+=[p is not None and p==g,p is not None and p!=g,g is not None and p!=g]
    def metric(a):
        tp,fp,fn=np.moveaxis(a,-1,0);f1=2*tp/np.maximum(1,2*tp+fp+fn)
        return np.stack([f1.mean(axis=-1),f1[...,:3].mean(axis=-1),f1[...,1],f1[...,2],f1[...,6]],axis=-1)
    rng=np.random.default_rng(20270102);rep=2000;d=[]
    for _ in range(rep):
        # Group resampling retains all rows within each numeric-masked template.
        n=rng.multinomial(len(keys),[1/len(keys)]*len(keys))
        a=metric(np.einsum("i,ijkl->jkl",n,x))
        d.append(a-a[0])
    d=np.asarray(d);base=metric(x.sum(axis=0));out={}
    fields=["all_field_macro_f1","triplet_macro_f1","weight_f1","quantity_f1","pack_f1"]
    for j,m in enumerate(modes):
        out[m]={k:dict(delta=float(base[j,i]-base[0,i]),lo=float(np.quantile(d[:,j,i],.025)),hi=float(np.quantile(d[:,j,i],.975))) for i,k in enumerate(fields)}
    return dict(rows=len(rows),groups=len(keys),replicates=rep,seed=20270102,baseline="naive",comparisons=out,
                note="Descriptive template-group bootstrap, not independent merchant/receipt uncertainty. Default-dependent improvement is source-label convention, not observed evidence.")
if __name__=="__main__":print(json.dumps(compute(Path(sys.argv[1])),sort_keys=True,indent=2))
