"""Replay unchanged M6 probability/consensus rule on M7's new transfer observations."""
from pathlib import Path
import sys,json
import m6,m7,benchmark as b
def run(cord,private):
 old=b.data(cord)[0]['train'];models={f:b.fit(old,True,f) for f in m6.F}
 rows=json.loads((private/'transfer.json').read_text());inputs=[]
 for r in rows:
  views={}
  for key,name in [('block','bi_sem'),('sparse','bi_sparse')]:
   v=r['views'][key];s,hand=m6.scores(v['words'],v['size'],models,True,True)
   views[name]=dict(fields=s,hand=hand,calls=1,failed=int(v['failed']),seconds=v['seconds'])
  inputs.append(dict(target=r['target'],views=views))
 return dict(n=len(inputs),cut=.65,results=m6.metrics(inputs,'bilingual_sparse',.65),
  strict85=m6.metrics(inputs,'bilingual_sparse',.85),strict95=m6.metrics(inputs,'bilingual_sparse',.95),
  notes='Unchanged M6 scoring, .05 cross-view agreement bonus and fixed cuts. Same new actual OCR and labels; no target tuning. OCR time only, unlike prior M6 time including extraction.')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True,indent=2))
