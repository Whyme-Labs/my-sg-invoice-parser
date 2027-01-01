"""Paired recognition/selection diagnostics from private cache, aggregate outputs only."""
import collections as C,json,sys
from m6 import predict,VARIANTS,F
def audit(rows):
 out={}
 for var in VARIANTS:
  c=C.Counter()
  for r in rows:
   base,_=predict(r,'eng_raw');now,_=predict(r,var)
   for f in F:
    g=r['target'][f]
    if g is None:continue
    x,s=base[f]['best'];y,t=now[f]['best'];x=x if s>=.65 else None;y=y if t>=.65 else None
    c[f+':present']+=1
    c[f+':rescues']+=x!=g and y==g;c[f+':regressions']+=x==g and y!=g
    c[f+':new_reach']+=str(g) not in base[f]['reach'] and str(g) in now[f]['reach']
    c[f+':lost_reach']+=str(g) in base[f]['reach'] and str(g) not in now[f]['reach']
    c[f+':missed_at_rank_given_reach']+=str(g) in now[f]['reach'] and y!=g
  out[var]=dict(c)
 return out
if __name__=='__main__':print(json.dumps(audit(json.load(open(sys.argv[1]))['rows']),sort_keys=True,indent=2))
