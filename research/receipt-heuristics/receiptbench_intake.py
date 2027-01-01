"""Aggregate source-label and family audit, no images or labels exported."""
import collections as C, json, zipfile, re, sys, unicodedata, hashlib
from decimal import Decimal
from pathlib import Path,PurePosixPath
import pyarrow.parquet as pq
import m6,m7,m8,benchmark as b
SHA='5461ca86983ffbbafdd8480eea4cf773c734fa9ee84f3c5929eb88260790f6dd'
IMAGE_SHA='3eddfd938e114ca6a65a29d578d6b44d166ed0c694fba68568a540f87c0499c4'
PIN='2e20fb6c4a482f1b61d68cf250be297c49f196b5'
CONTACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)|(?<!\d)01[016789][- ]\d{3,4}[- ]\d{4}(?!\d)')
def exact_money(v):
 # Distinguish lexical evidence format from standardized target. Refuse
 # ambiguous comma-only fractions and mixed separators not in this contract.
 if type(v)!=str:return None
 s=unicodedata.normalize('NFKC',v).strip()
 if not re.fullmatch(r'-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]{2})?',s):return None
 return int(Decimal(s.replace(',',''))*100)
def ordered_date(v):
 if type(v)!=str:return None
 s=unicodedata.normalize('NFKC',v).strip()
 m=re.fullmatch(r'([0-9]{1,4})([-./])([0-9]{1,2})\2([0-9]{1,4})',s)
 if not m:return None
 a,b,c=m[1],m[3],m[4]
 if (len(a)==4 and 1<=int(b)<=12 and 1<=int(c)<=31) or (len(c) in (2,4) and 1<=int(a)<=31 and 1<=int(b)<=31 and min(int(a),int(b))<=12):return tuple(map(int,(a,b,c)))
 return None
def members(z,suffix):
 out={};duplicates=set()
 for i in z.infolist():
  p=PurePosixPath(i.filename)
  if p.is_absolute() or '..' in p.parts:raise ValueError('unsafe member')
  if i.is_dir() or p.parts[0]=='__MACOSX' or p.suffix.casefold() not in suffix:continue
  if i.file_size>40_000_000:raise ValueError('member too large')
  if p.stem in out:duplicates.add(p.stem)
  out[p.stem]=i
 for k in duplicates:out.pop(k,None)
 return out,duplicates
def roster(items):
 return tuple(sorted(x for x in (m8.name(i.get('content')) for i in items if isinstance(i,dict)) if x))
def sellers(d):
 return tuple(sorted(set(x for x in (m6.merchant_key(s) for s in d['seller_name']) if x)))
def source_overlap(folder,old,new,rb):
 rq,_=m6.read_labels(folder);rq_family={r['family'] for r in rq if r['family']}
 rq_roster=set()
 with zipfile.ZipFile(folder/'test_label.zip') as z:
  for i in z.infolist():
   if not i.filename.endswith('.json'):continue
   q=[m8.name(r['answer']) for r in json.loads(z.read(i)) if r['source']=='Human' and re.fullmatch(r'what is the name of item [1-4]\?',r['question'].casefold()) and isinstance(r['answer'],str) and r['answer'].casefold() not in ('not available','n/a','unknown','none')]
   key=tuple(sorted(x for x in q if x))
   if len(key)>=2:rq_roster.add(key)
 cord_roster=set()
 paths=[(next(old.glob(s+'*.parquet')),sha) for s,sha in b.SHA.items()]+[(new/m7.FILE,m7.SHA)]+[(new/f,sha) for f,sha in m8.FILES.items()]
 for p,sha in paths:
  assert m6.sha_file(p)==sha
  for r in pq.read_table(p,columns=['ground_truth']).to_pylist():
   k=tuple(sorted(x['name'] for x in m8.menu(json.loads(r['ground_truth'])) if x['name']))
   if len(k)>=2:cord_roster.add(k)
 return rq_family,rq_roster,cord_roster
def run(labelzip,rq,old,new,imagezip=None):
 assert m6.sha_file(labelzip)==SHA
 rqm,rqr,cr=source_overlap(rq,old,new,None)
 rows=[];stats=C.Counter();types=C.defaultdict(C.Counter);rosters=C.Counter();seller_count=C.Counter()
 with zipfile.ZipFile(labelzip) as z:
  entries,dups=members(z,{'.json'});stats['duplicate_label_stems']=len(dups)
  for key,i in sorted(entries.items()):
   d=json.loads(z.read(i));s=sellers(d);rr=roster(d['detail'])
   raw=exact_money(d['orig_total']);std=exact_money(d['std_total']);dt=ordered_date(d['orig_invoice_time'])
   sc=CONTACT.search(str(d)) is not None
   t=types[d['type']]
   for c in (stats,t):
    c['rows']+=1;c['orig_total_nonempty']+=bool(d['orig_total'].strip());c['orig_total_strict_parse']+=raw is not None
    c['std_total_strict_parse']+=std is not None;c['both_total_parse']+=raw is not None and std is not None
    c['both_parse_total_disagree']+=raw is not None and std is not None and raw!=std
    c['std_only_parse']+=raw is None and std is not None
    c['orig_ordered_date_parse']+=dt is not None;c['orig_date_nonempty']+=bool(d['orig_invoice_time'].strip())
    c['known_seller']+=bool(s);c['multiple_sellers']+=len(s)>1;c['privacy_pattern']+=sc
    c['seller_exact_rqa_overlap']+=any(m6.H(x) in rqm for x in s)
    c['multi_roster_rqa_overlap']+=rr in rqr;c['multi_roster_cord_overlap']+=rr in cr
   if s:seller_count.update(s)
   if len(rr)>=2:rosters[rr]+=1
   rows.append((key,s,rr,raw,std,dt,sc,d['type']))
 stats['unique_normalized_seller_strings']=len(seller_count)
 stats['multi_roster_repeat_rows']=sum(v for v in rosters.values() if v>1)
 # Transitive source-label grouping, exact seller OR exact multi-item roster.
 parent=list(range(len(rows)));seen={}
 def root(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i,(_,s,rr,raw,std,dt,sc,typ) in enumerate(rows):
  for k in [('seller',x) for x in s]+([('roster',rr)] if len(rr)>=2 else []):
   if k in seen:parent[root(i)]=root(seen[k])
   else:seen[k]=i
 groups=C.defaultdict(list)
 for i,row in enumerate(rows):groups[root(i)].append(row)
 stats['label_family_components']=len(groups);stats['largest_component']=max(map(len,groups.values()))
 stats['quarantined_components_cross_source_or_contact']=sum(any(r[6] or any(m6.H(x) in rqm for x in r[1]) or r[2] in rqr or r[2] in cr for r in g) for g in groups.values())
 stats['quarantined_rows_cross_source_or_contact']=sum(len(g) for g in groups.values() if any(r[6] or any(m6.H(x) in rqm for x in r[1]) or r[2] in rqr or r[2] in cr for r in g))
 image=None
 if imagezip and imagezip.exists():
  assert m6.sha_file(imagezip)==IMAGE_SHA
  with zipfile.ZipFile(imagezip) as z:
   im,dups=members(z,{'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'})
   l={r[0] for r in rows}
   image=dict(unique_image_stems=len(im),duplicate_image_stems=len(dups),matched=len(set(im)&l),label_only=len(l-set(im)),image_only=len(set(im)-l))
 return dict(pin=PIN,annotation_sha=SHA,image_sha=IMAGE_SHA,stats=dict(stats),types={k:dict(v) for k,v in sorted(types.items())},image_join=image,
  limitations='Exact seller and multi-item roster only; no proof of source independence, no visual evidence or complete privacy audit, no training allowed. Strict parses do not prove printed evidence; standardized totals are not interchangeable with original.')
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
