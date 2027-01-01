"""Post-evaluation diagnostic: isolate cutoff from added observation; reference OCR ceiling."""
import sys
from pathlib import Path
from m2 import *
if __name__=='__main__':
 p=Path(sys.argv[2]);c=json.loads((p/'private-cache.json').read_text())
 r={k:{'threshold_matched_psm6':evaluate(rows,('single','psm6',0,0,.65))} for k,rows in c.items()}
 data,_=s.load(Path(sys.argv[1]))
 old={x['family'] for x in s.choose(data['test'])}
 t=s.choose([x for x in data['test'] if x['family'] not in old],44);d=s.choose(data['dev'],28)
 model=b.fit(data['train'],True,'total_price')
 for k,rows in [('dev',d),('test',t)]:
  r[k]['reference_same_ranker']=s.metrics(rows,b.score(model,rows,True),0)
 print(json.dumps(r,sort_keys=True,indent=2))
