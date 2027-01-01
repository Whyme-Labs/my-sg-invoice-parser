"""Paired outcomes on frozen cache; aggregate only, no source values or identifiers."""
import json,sys,collections as C
from m5 import predict,F
def run(cache,result):
 out={}
 for split,rows in [('held',cache['held']),('official',[r for r in cache['held'] if r['official']])]:
  v={};base=result['variants']['raw']
  for name,s in result['variants'].items():
   c=C.Counter();families={}
   for r in rows:
    for f in F:
     g=r['target'][f]
     a,_=predict(r,base['policy']);z,_=predict(r,s['policy'])
     def accepted(x,config):
      p,score=x[f]['best'];return p if score>=config['cuts'][f] else None
     p=accepted(a,base);q=accepted(z,s)
     if g is not None:
      c[f+':present']+=1;c[f+':rescues']+=p!=g and q==g;c[f+':regressions']+=p==g and q!=g
      c[f+':newly_reachable']+=str(g) not in a[f]['reachable'] and str(g) in z[f]['reachable']
     if f=='total_price':
      u=families.setdefault(r['family'],[0,0,0])
      u[0]+=g is not None;u[1]+=g is not None and q==g;u[2]+=q is not None and q!=g
   c['families']=len(families);c['labeled_families']=sum(x[0]>0 for x in families.values())
   c['families_all_present_total_correct']=sum(x[0]>0 and x[0]==x[1] for x in families.values())
   c['families_with_total_disagreement']=sum(x[2]>0 for x in families.values())
   v[name]=dict(c)
  out[split]=v
 return out
if __name__=='__main__':print(json.dumps(run(json.load(open(sys.argv[1])),json.load(open(sys.argv[2]))),sort_keys=True,indent=2))
