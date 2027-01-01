"""CLI: python predict.py sample.json [--data local-cord-data]"""
import argparse,json
from pathlib import Path
from receipt import FIELDS,candidates,baseline
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--data',type=Path);args=p.parse_args()
    inp=json.loads(args.input.read_text());cs=candidates(inp['words'],inp['size'])
    result={}
    if args.data:
        from benchmark import data,fit,score,metrics
        rows,_=data(args.data)
        for field in FIELDS:
            m=fit(rows['train'],True,field)
            ds=score(m,rows['validation'],True)
            grid={str(t):metrics(rows['validation'],ds,t,field) for t in (0.,.4,.5,.6,.7,.8,.9,.95,.98)}
            t=float(max(grid,key=lambda t:(grid[t]['f1'],float(t))))
            (v,p),=score(m,[{'cs':cs}],True)
            result[field]=(v if p>=t else None,p)
    else:
        result={f:(baseline(cs,f),None) for f in FIELDS}
    # Never claim a currency or authorize payment. Evidence lists all visible supporting occurrences.
    out={}
    for f,(v,p) in result.items():
        out[f]={'amount':None if v is None else f'{v/100:.2f}','score':p,'evidence':[] if v is None else [{'text':c['raw'],'box':c['box']} for c in cs if c['value']==v]}
    print(json.dumps({'mode':'learned_research' if args.data else 'handwritten_research','needs_review':True,'fields':out},indent=2))
if __name__=='__main__':main()
