"""Held token-role diagnostics and annotation-transcription upper comparison (no tuning)."""
from pathlib import Path
import json,sys,collections as C,math
import m8
def run(private):
 train=json.loads((private/'train.json').read_text());test=json.loads((private/'test.json').read_text())
 models={k:m8.fit(train,k) for k in ('linear','tree')}
 policy=json.loads((private/'policy.json').read_text());champ=policy['champion']
 diag={}
 for view in ('block','sparse'):
  confusion={k:C.Counter() for k in ('linear','tree','mix')};audit=C.Counter()
  for r in test:
   w,h=r['source_size'];vw,vh=r['views'][view]['size']
   if abs(math.log((w/h)/(vw/vh)))>.08:audit['aspect_mismatch_views']+=1;continue
   obs=m8.observations(r,view,True);_,ss=m8.probs(r,view,models)
   if not ss:continue
   ss['mix']=m8.blend(ss['linear'],ss['tree'],.5)
   y=[t[2] for row in obs for t in row];audit['tokens']+=len(y);audit['aligned']+=sum(t is not None for t in y)
   for k,probs in ss.items():
    for truth,p in zip(y,probs):
     if truth is None:continue
     pred=max(p,key=lambda f:(p[f],f));confusion[k][truth+':'+pred]+=1
  by={}
  for k,c in confusion.items():
   f={}
   for label in m8.FIELDS+('other',):
    correct=c[label+':'+label];gold=sum(v for a,v in c.items() if a.split(':')[0]==label);pred=sum(v for a,v in c.items() if a.split(':')[1]==label)
    f[label]=dict(gold=gold,pred=pred,correct=correct,f1=2*correct/max(1,gold+pred))
   by[k]=dict(fields=f,confusion=dict(c))
  diag[view]=dict(audit=dict(audit),models=by)
 # Same held images, but source transcriptions and boxes rather than OCR; labels not used as features.
 annotated=[]
 for r in test:
  w,h=r['source_size']
  words=[]
  for t in r['reference_boxes']:
   x1,y1,x2,y2=t['box'];words.append(dict(text=t['text'],x1=x1*w,y1=y1*h,x2=x2*w,y2=y2*h))
  v=dict(words=words,size=[w,h],seconds=0.,failed=False)
  annotated.append(dict(key=r['key'],gold=r['gold'],views={'block':v,'sparse':v}))
 cache=m8.predict_all(annotated,models)
 configs=list(policy['chosen'].values())
 ref=m8.evaluate_grid(annotated,cache,models,configs)
 return dict(token_roles=diag,reference_transcription=ref,
  note='Geometry-aligned held token roles are a subset proxy, excluding unmatched OCR; annotation transcription is curated, not actual image or a named visual model. No held tuning.')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,indent=2))
