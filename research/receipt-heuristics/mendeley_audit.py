"""Local source overlap audit, no external training or source text export."""
import collections as C,glob,io,json,os,re,zipfile,sys
from pathlib import Path
import openpyxl
import pyarrow.parquet as pq
import m8,m7,m6,benchmark as b
SHA='04cdad4178a42459c3a60187cfb3cddd58dfb1c4a6c7d9136cda73cd6b66de25'
def sig(items):
 # Preserve nonempty literal normalized item names, multiplicity and normalized printed quantities/prices.
 names=tuple(sorted(x['name'] for x in items if x['name'] is not None))
 tuples=tuple(sorted((x['name'],str(x['qty']),str(x['price'])) for x in items if x['name'] is not None))
 return names,tuples
def run(old,new,release):
 assert m6.sha_file(release)==SHA
 paths=[]
 for s,sha in b.SHA.items():
  p=next(old.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;paths.append(p)
 p=new/m7.FILE;assert m6.sha_file(p)==m7.SHA;paths.append(p)
 for f,sha in m8.FILES.items():
  p=new/f;assert m6.sha_file(p)==sha;paths.append(p)
 index=[C.Counter(),C.Counter()];n=0
 for p in paths:
  for row in pq.read_table(p,columns=['ground_truth']).to_pylist():
   items=m8.menu(json.loads(row['ground_truth']));a,b2=sig(items);index[0][a]+=1;index[1][b2]+=1;n+=1
 assert n==1000
 result={}
 with zipfile.ZipFile(release) as z:
  assert not any(x.filename.startswith('/') or '..' in Path(x.filename).parts for x in z.infolist())
  for x in z.infolist():
   name=Path(x.filename).name
   if name not in ('_$hasil analisa aldo.xlsx','data training.xlsx'):continue
   w=openpyxl.load_workbook(io.BytesIO(z.read(x)),read_only=True,data_only=True);rows=list(w.worksheets[0].values)[1:]
   stats=C.Counter();stats['rows']=len(rows);testgroups=C.defaultdict(list)
   for row in rows:
    raw=row[1] if name.startswith('_') else row[6]
    raw=raw.strip();raw=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw,flags=re.I)
    try:d=json.loads(raw)
    except (ValueError,TypeError):stats['invalid_json']+=1;continue
    if not isinstance(d,dict) or not isinstance(d.get('items'),list):stats['invalid_schema']+=1;continue
    items=[dict(name=m8.gold_val(i.get('name'),'name'),qty=m8.gold_val(i.get('count'),'qty'),price=m8.gold_val(i.get('price'),'price')) for i in d['items'] if isinstance(i,dict)]
    a,b2=sig(items);stats['parsed']+=1;stats['has_name']+=bool(a);stats['multi_named']+=len(a)>=2
    stats['name_sig_match']+=bool(a) and a in index[0];stats['multi_name_sig_match']+=len(a)>=2 and a in index[0]
    stats['unique_name_sig_match']+=bool(a) and index[0][a]==1
    stats['tuple_sig_match']+=bool(b2) and b2 in index[1];stats['multi_tuple_sig_match']+=len(b2)>=2 and b2 in index[1]
    if not name.startswith('_'):testgroups[row[9]].append((a,b2))
    if name.startswith('_'):
     stats['contact_like_input']+=bool(re.search(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?:\d[ -]?){12,19}',str(row[0])))
   if testgroups:
    stats['distinct_receipt_ids']=len(testgroups);stats['three_row_receipt_groups']=sum(len(v)==3 for v in testgroups.values());stats['consistent_expected_per_receipt']=sum(len(set(v))==1 for v in testgroups.values());stats['distinct_receipt_name_match']=sum(bool(v[0][0]) and v[0][0] in index[0] for v in testgroups.values());stats['distinct_receipt_tuple_match']=sum(bool(v[0][1]) and v[0][1] in index[1] for v in testgroups.values())
   result['train_text_800' if name.startswith('_') else 'prediction_expected_90']=dict(stats)
 return dict(source_sha=SHA,cord_rows=n,results=result)
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
