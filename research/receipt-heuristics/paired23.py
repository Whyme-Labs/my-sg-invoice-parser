"""Paired receipt-family aggregate uncertainty and source annotation audit."""
import json,sys,random,collections as C
from pathlib import Path
from decimal import Decimal
import pyarrow.parquet as pq
import m23

def paired(rows):
    rng=random.Random(230123);out={}
    for name,base,new in [('photo_degradation','clean_fast','photo_fast'),('best_vs_fast','photo_fast','photo_best'),('adaptive_vs_fast','photo_fast','adaptive')]:
        res={}
        for metric,denom in [('bag_exact','gold'),('exact','gold'),('amount_exact','amount_words'),('edits','chars')]:
            def delta(rr):
                def ratio(k):return sum(r['scores'][k].get(metric,0) for r in rr)/max(1,sum(r['scores'][k].get(denom,0) for r in rr))
                return ratio(new)-ratio(base)
            d=sorted(delta([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(2000))
            res[metric]=dict(delta=delta(rows),ci95=[d[49],d[1949]])
        res['total_rescue']=sum(not r['scores'][base]['total_reachable'] and r['scores'][new]['total_reachable'] for r in rows)
        res['total_regression']=sum(r['scores'][base]['total_reachable'] and not r['scores'][new]['total_reachable'] for r in rows)
        res['total_union_reach']=sum(bool(r['scores'][base]['total_reachable'] or r['scores'][new]['total_reachable']) for r in rows)
        out[name]=res
    return out

def run(root):
    p=pq.ParquetFile(root/'eval0.parquet');idx,seal=m23.choose(p)
    assert seal==json.loads((root/'seal.json').read_text())
    rr=p.read(columns=['id','locale','fields','words','words_photo']).to_pylist()
    selected=[rr[i] for i in idx]
    cache=[json.loads(x) for x in (root/'obs.jsonl').read_text().splitlines()]
    assert {x['id'] for x in cache}=={r['id'] for r in selected}
    audit=C.Counter()
    for r in selected:
        g=json.loads(r['words']);ph=json.loads(r['words_photo']);f=json.loads(r['fields']);v=int(Decimal(str(f['total']))*100)
        audit['gold_total_single_word']+=any(m23.amount(x['text'],r['locale'])==v for x in g)
        audit['words_photo_exact_same_order']+=([x['text'] for x in g]==[x['text'] for x in ph])
        for a in [g,ph]:
            audit['boxes']+=len(a);audit['invalid_boxes']+=sum(m23.box(b)[2]<=m23.box(b)[0] or m23.box(b)[3]<=m23.box(b)[1] for b in a)
    return dict(selection=seal['selection'],audit=dict(audit),paired=paired(cache),limitations='Bootstrap resamples distinct exact merchant-name groups from same synthetic generator. No independent real-domain significance claim. Total union is oracle candidate coverage, not accepted extraction.')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,indent=2))
