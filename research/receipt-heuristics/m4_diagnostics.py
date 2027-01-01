"""Aggregate candidate reachability diagnostics; never print raw amounts."""
import json,sys,statistics,collections as C
from receipt import FIELDS
def audit(rows):
    c=C.Counter();counts={v:[] for v in ('reference','psm6','contrast4')}
    fields={f:C.Counter() for f in FIELDS}
    for r in rows:
        value_sets={v:{int(n) for f in FIELDS for n in d['fields'][f]} for v,d in r['views'].items()}
        for v,ns in value_sets.items():counts[v].append(len(ns))
        for f,g in r['target'].items():
            if g is None:continue
            d=fields[f];d['present']+=1;c['present']+=1
            a=value_sets['psm6'];z=value_sets['contrast4'];un=a|z
            for k,flag in [('reference',g in value_sets['reference']),('primary',g in a),('alternate',g in z),('union',g in un)]:
                d[k]+=flag;c[k]+=flag
            if g not in un and g!=0:
                # Integer ratios are plausible separator/scale diagnostics, NOT corrected candidates.
                for factor in (10,100,1000):
                    yes=g*factor in un or (g%factor==0 and g//factor in un)
                    d['missing_ratio'+str(factor)]+=yes;c['missing_ratio'+str(factor)]+=yes
                # OCR strings with one decimal digit differing versus true amount, ignoring localization.
                gs=str(g)
                n=any(len(str(v))==len(gs) and sum(a!=b for a,b in zip(str(v),gs))==1 for v in un)
                d['missing_one_digit_substitution']+=n;c['missing_one_digit_substitution']+=n
    return dict(c,fields={f:dict(x) for f,x in fields.items()},
                mean_distinct_candidates={v:statistics.mean(n) for v,n in counts.items()},
                n=len(rows))
if __name__=='__main__':
    cache=json.load(open(sys.argv[1]))
    print(json.dumps({k:audit(cache[k]) for k in ('dev','test')},sort_keys=True,indent=2))
