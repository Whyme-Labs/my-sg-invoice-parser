"""Source-only audit of CORU item IE as a future KIE benchmark. No model fitting."""
import csv,collections,unicodedata,json,sys,hashlib,re
from pathlib import Path
PIN='b032b74f26346da8c4c090d37079b51adbadcb6d'
HASHES={'train':'e48ba80ff9cac0e024bf61fde9ff24ecf8b1e2fe3836065839df880af79c3bb9',
        'val':'f2e118e5830f46984394a37dc1d75e5d3c9fc441aac2189f1c00a7039d1b32fb',
        'test':'792513e8d20a00cb4b89c56550ff1cdae5ac1596200f4567f87d82f5b31a81b8'}
FIELDS=['Item_Name','class','Brand','Weight','Number of units','Size of units','Price','T.Price','Pack','Unit']
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def tokens(s):
    n="".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in norm(s))
    return re.findall(r"[^\W_]+",n)
def contains(a,b):return bool(b) and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1))
def audit(root):
    by={}
    for s,h in HASHES.items():
        p=root/(s+'.csv');assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        with p.open(encoding='utf-8-sig') as f:
            r=csv.DictReader(f);assert r.fieldnames==FIELDS;by[s]=list(r)
        assert all(list(x)==FIELDS and all(v is not None for v in x.values()) for x in by[s])
    assert [len(by[s]) for s in ('train','val','test')]==[7000,1500,1500]
    def uniq(s):return {norm(x['Item_Name']) for x in by[s]}
    counts={s:dict(rows=len(rs),unique_names=len(uniq(s)),blank_names=sum(not norm(x['Item_Name']) for x in rs),
                   field_nonempty={k:sum(bool(norm(x[k])) for x in rs) for k in FIELDS}) for s,rs in by.items()}
    seen=uniq('train')|uniq('val');g=collections.defaultdict(set)
    for rs in by.values():
        for x in rs:g[norm(x['Item_Name'])].add(tuple(norm(x[k]) for k in ['Brand','Weight','Number of units','Size of units','Pack','Unit']))
    visibility={}
    for split,rs in by.items():
        visibility[split]={}
        for f in FIELDS[2:]:
            vals=[x for x in rs if norm(x[f])]
            visibility[split][f]=dict(nonempty=len(vals),literal_token_span=sum(contains(tokens(x["Item_Name"]),tokens(x[f])) for x in vals),value_one=sum(norm(x[f])=="1" for x in vals))
    return dict(pin=PIN,sha256=HASHES,counts=counts,visibility=visibility,train_val_name_overlap=len(uniq('train')&uniq('val')),
                test_prior_name_overlap=len(uniq('test')&seen),test_rows_prior_name_overlap=sum(norm(x['Item_Name']) in seen for x in by['test']),
                name_conflicting_attributes=sum(len(v)>1 for v in g.values()),
                note='Exact normalized names only; no parent receipt IDs or independently verified family split. No training or labels exported.')
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2,sort_keys=True))
