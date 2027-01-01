"""Research only: candidate union with explicit observable span boundaries."""
import json, sys, collections as C, re, statistics, math
from pathlib import Path
import m6,m14,m15,m16,m17,m18,receiptbench_intake as src
from receipt import geometry
SEED='receiptbench-m19-2027-01-02'
# Generic document-role markers, not merchant names or data-derived lexicon.
STOP=re.compile(r'(?i)\b(?:receipt|invoice|tax|vat|gst|tel|phone|date|time|cashier|customer|payment|total|card|www|address|reference|order|booking)\b')
def name_evidence(views):
    out=C.defaultdict(list)
    for key,v in views.items():
        w,h=v['size'];rows=geometry(v['words'])
        for i,row in enumerate(rows):
            y=(min(t[2] for t in row)+max(t[4] for t in row))/2/h
            if y>.38 or i>=14:continue
            ht=statistics.median(max(1,t[4]-t[2]) for t in row)
            # Separate columns when there is a conspicuous space between boxes.
            chunks=[[]]
            for t in row:
                if chunks[-1] and t[1]-chunks[-1][-1][3]>2.5*ht:chunks.append([])
                chunks[-1].append(t)
            for chunk in chunks:
                s=' '.join(t[0] for t in chunk)
                if not s or m18.ADDRESS.search(s):continue
                spans=[(s,1.)]
                # A metadata suffix is a boundary, not omitted within a name.
                mat=STOP.search(s)
                if mat and mat.start()>0:spans.append((s[:mat.start()].strip(' ,:-|'),.85))
                for mat in m18.CORP.finditer(s):
                    if mat.end()<len(s):spans.append((s[:mat.end()].strip(),.7))
                for txt,boundary in spans:
                    if not txt or STOP.search(txt):continue
                    alpha=sum(c.isalpha() for c in txt)/max(1,sum(c.isalnum() for c in txt))
                    n=m6.merchant_key(txt)
                    if len(n)<2 or alpha<.65:continue
                    out[n].append((key,y,ht/h,boundary,bool(m18.CORP.search(txt)),alpha))
    return out
def union_rank(views):
    base=m14.aggregate(views)['merchant'];co=m18.merchant(views);ev=name_evidence(views)
    pool=set(base)|set(co)|set(ev)
    # Rank percentiles are bounded and comparable despite different score scales.
    def ranks(scores):
        return {v:1/(1+i*.3) for i,v in enumerate(sorted(scores,key=lambda v:(-scores[v],v)))}
    b=ranks(base);c=ranks(co);scores={}
    for n in pool:
        e=ev.get(n,[])
        if e:
            best=max(e,key=lambda t:(.7*t[3]+.25*t[4]+.15*(1-t[1])+min(.25,5*t[2]),-t[1]))
            agreement=len({t[0] for t in e if abs(t[1]-best[1])<=.04})>1
            q=.40*best[3]+.14*best[4]+.14*(1-best[1])+min(.16,5*best[2])+.10*agreement
        else:q=0
        # Preserve all candidates; corroborated span outranks arbitrary substring.
        scores[n]=.24*b.get(n,0)+.36*c.get(n,0)+.40*q
    return {'base':base,'coherent':co,'union':scores}
def choose(rows,eligible,exclude,p15,p16,p17,p18,fp,others,sr):
    # Restore all prior cohort seals before identifying new groups.
    for p,seed,n,tag in [(p15,m15.SEED,36,'cohort'),(p16,m16.SEED,48,'held'),(p17,m17.SEED,48,'held')]:
        rr=m18.select(rows,eligible,exclude,seed,n,tag)
        assert m6.digest([r[0] for r in rr])==json.loads((p/'seal.json').read_text())['selection']
        exclude.update(r[0] for r in rr)
    assert len(exclude)==132
    sm={r['seller'] for r in sr if r['seller']};flagged=[list(r) for r in rows]
    for r in flagged:r[3]=r[3] or any(x in sm for x in r[1])
    ix,a=m15.families(flagged,fp,others)
    prev=json.loads((p18/'rb-seal.json').read_text());assert a==prev['quarantine']
    rr=m18.select(rows,[i for i in ix if rows[i][0] not in exclude],exclude,m18.SEED,40,'held')
    assert m6.digest([r[0] for r in rr])==prev['selection']
    exclude.update(r[0] for r in rr);assert len(exclude)==172
    avail=[i for i in ix if rows[i][0] not in exclude];assert len(avail)==1480
    chosen=m18.select(rows,avail,exclude,SEED,56,'held')
    return chosen,dict(selection=m6.digest([r[0] for r in chosen]),prior_excluded=len(exclude),remaining=len(avail)-len(chosen),types=dict(C.Counter(r[6] for r in chosen)),quarantine=a)
def metrics(data):
    names=('base','coherent','union','union_selective')
    results={n:C.Counter() for n in names};paired={n:C.Counter() for n in names[1:]}
    for o,g in data:
        pools=union_rank(o);pool=pools['union'];ranks=sorted(pool,key=lambda v:(-pool[v],v));candidate=ranks[0] if ranks else None
        selective=candidate if candidate is not None and pool[candidate]>=.64 and (len(ranks)==1 or pool[candidate]-pool[ranks[1]]>=.08) else None
        p={k:m15.rank(v) for k,v in pools.items()};p['union_selective']=selective
        for k,v in p.items():
            c=results[k];c['n']+=1;c['reach']+=g in pools['union' if k=='union_selective' else k]
            c['correct']+=v==g;c['accepted']+=v is not None;c['wrong']+=v is not None and v!=g
            if k!='base':
                c=paired[k];c['rescue']+=p['base']!=g and v==g;c['regression']+=p['base']==g and v!=g
        assert set(pools['base'])<=set(pool) and set(pools['coherent'])<=set(pool)
    return dict(metrics={k:dict(v,f1=2*v['correct']/max(1,v['n']+v['accepted']),conditional_correct=v['correct']/max(1,v['reach'])) for k,v in results.items()},paired={k:dict(v) for k,v in paired.items()})
if __name__=='__main__':
    folder,root,old,new,rq,p15,p16,p17,p18,cache,tess=map(Path,sys.argv[1:])
    assert m6.sha_file(root/'ReceiptBench_json_v1.zip')==src.SHA and m6.sha_file(root/'ReceiptBench_image_v1.zip')==src.IMAGE_SHA
    rows=m18.rb_rows(root,rq,old,new);fp=json.loads((p15/'rb-fp.json').read_text())
    others={k:json.loads((p15/f).read_text()) for k,f in [('cord','cord-fp.json'),('receiptqa','rq-fp.json'),('korie','korie-fp.json')]}
    ix,a=m15.families(rows,fp,others);assert a==json.loads((p15/'seal.json').read_text())['audit']
    sr=m18.sroie_rows(folder)
    chosen,seal=choose(rows,ix,set(),p15,p16,p17,p18,fp,dict(others,sroie=json.loads((p18/'sroie-fp.json').read_text())),sr)
    sp=cache/'seal.json'
    if sp.exists():assert json.loads(sp.read_text())==seal
    else:sp.write_text(m6.canon(seal)+'\n')
    obs=m15.observe(root,chosen,cache,tess)
    data=[(o['views'],r[1][0]) for o,r in zip(obs,chosen) if not o['quarantine']]
    print(json.dumps(dict(seal=seal,scored=len(data),excluded=len(obs)-len(data),**metrics(data)),sort_keys=True,indent=2))
