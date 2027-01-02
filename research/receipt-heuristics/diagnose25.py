"""Aggregate error decomposition; title text and labels are never emitted."""
import collections as C,json,sys
from pathlib import Path
from m25 import *
def compute(root):
    rows,_,seal=source_split(load(root));c=C.Counter();byfield={f:C.Counter() for f in FIELDS}
    for r in rows:
        raw=r["Item_Name"];a=detect(raw,"naive");b=detect(raw,"role");d=detect(raw,"role_default")
        for f in FIELDS:
            g=canonical(f,r[f]);x=canonical(f,a[f].value) if a[f] else None;y=canonical(f,b[f].value) if b[f] else None;z=canonical(f,d[f].value) if d[f] else None
            v=byfield[f];v["n"]+=1;v["always_null_correct"]+=g is None
            v["naive_only_correct"]+=x==g and y!=g;v["role_only_correct"]+=y==g and x!=g
            v["both_correct"]+=x==g and y==g;v["both_wrong"]+=x!=g and y!=g
            if d[f] and d[f].status=="dataset_default":
                v["defaults"]+=1;v["defaults_correct"]+=z==g
            if f=="Weight" and g is not None and x==g and y!=g:
                c["naive_correct_role_wrong_present"]+=1
                aa=list(WS.finditer(fold(raw)));bb=list(W.finditer(fold(raw)))
                if aa and aa[0].group("unit") not in U:c["ambiguous_shorthand"]+=1
                elif len({canonical("Weight",m.group()) for m in bb})>1:c["conflicting_weights"]+=1
                elif not bb:c["no_unambiguous_span"]+=1
                else:c["other"]+=1
    return dict(rows=len(rows),field_error_counts={f:dict(v) for f,v in byfield.items()},weight_naive_only_cause=dict(c),
                note="Always-null is a missing-label accuracy baseline only, not positive F1. Paired correctness includes jointly absent fields.")
if __name__=="__main__":print(json.dumps(compute(Path(sys.argv[1])),sort_keys=True,indent=2))
