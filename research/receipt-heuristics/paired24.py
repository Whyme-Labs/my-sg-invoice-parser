"""Deterministic paired crop bootstrap; filename groups are provisional, not proven families."""
import json,sys
import numpy as np
from m24 import pick,VARIANTS
def compute(path):
    rows=[json.loads(l) for l in open(path)]
    rows=[r for r in rows if r["kind"]=="line" and not any(x["output_contact"] for x in r["obs"].values())]
    # Same policies as m24, no label-driven selection.
    for r in rows:
        o=r["obs"]
        o["fast_dual_conf"]=pick(o["fast_en_ar"],o["fast_ar_en"])
        o["best_dual_conf"]=pick(o["best_en_ar"],o["best_ar_en"])
        o["fast_height_conf"]=pick(o["fast_en_ar"],o["fast_up"]) if "fast_up" in o else o["fast_en_ar"]
    groups=[np.array([i for i,r in enumerate(rows) if r["script"]==s]) for s in ("en","ar","mix","other")]
    rng=np.random.default_rng(20270102)
    idx=np.concatenate([rng.choice(g,size=(2500,len(g)),replace=True) for g in groups if len(g)],axis=1)
    cols=["chars","ced","words","wed","exact","has_num","num_exact"]
    a=np.array([[r["obs"]["fast_en_ar"][k] for k in cols] for r in rows],float)
    def measures(x):
        sums=x.sum(axis=-2)
        return np.stack([sums[...,1]/np.maximum(1,sums[...,0]),sums[...,3]/np.maximum(1,sums[...,2]),
                         sums[...,4]/x.shape[-2],sums[...,6]/np.maximum(1,sums[...,5])],axis=-1)
    base=measures(a);boot=measures(a[idx]);out={}
    for n in list(VARIANTS)+["fast_dual_conf","best_dual_conf","fast_height_conf"]:
        b=np.array([[r["obs"][n][k] for k in cols] for r in rows],float)
        delta=measures(b)-base; bd=measures(b[idx])-boot
        out[n]={k:{"delta":round(float(delta[i]),6),"lo":round(float(np.quantile(bd[:,i],.025)),6),"hi":round(float(np.quantile(bd[:,i],.975)),6)} for i,k in enumerate(("cer","wer","exact","numeric_exact"))}
    return {"rows":len(rows),"replicates":2500,"seed":20270102,"strata":[len(g) for g in groups],"note":"Descriptive paired crop intervals, not population or verified receipt-family inference.","baseline":"fast_en_ar","comparisons":out}
if __name__=="__main__":print(json.dumps(compute(sys.argv[1]),sort_keys=True,indent=2))
