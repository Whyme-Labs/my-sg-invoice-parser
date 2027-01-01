"""Matched-call acquisition control; selection by predeclared hash order, never target."""
import sys,json
from pathlib import Path
from m2 import *
def compare(records,policies):
    res={}
    for name in ('adaptive_budget_1_5','adaptive_budget_1_75'):
        p=policies[name]; n=sum(len(acquire(r,p))==2 for r in records)
        outcomes=[]
        for seed in range(32):
            keys={r['key'] for r in sorted(records,key=lambda r:s.H(['matched-control',seed,r['key']]))[:n]}
            rows=[]
            # Same scoring and exact call count; ablation replaces selection with hash.
            for r in records:
                v=['psm6',p[1]] if r['key'] in keys else ['psm6'];q=select(r,v,p[3],p[4])
                rows.append((q,r['target'],any(r['target'] in r['views'][w]['vals'] for w in v)))
            outcomes.append(dict(correct=sum(q==g and q is not None for q,g,_ in rows),
                wrong=sum(q!=g and q is not None for q,g,_ in rows),reachable=sum(z for _,_,z in rows)))
        res[name]=dict(extra_calls=n,adaptive=evaluate(records,p),control={k:dict(min=min(x[k] for x in outcomes),max=max(x[k] for x in outcomes),mean=statistics.mean(x[k] for x in outcomes)) for k in outcomes[0]})
    return res
if __name__=='__main__':
    path=Path(sys.argv[1]);rec=json.loads((path/'private-cache.json').read_text());pol=json.loads((path/'frozen-policies.json').read_text())
    print(json.dumps({k:compare(v,pol) for k,v in rec.items()},sort_keys=True,indent=2))
