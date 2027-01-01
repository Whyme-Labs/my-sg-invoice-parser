"""Frozen ReceiptQA header diagnostic, no training, only aggregate counts."""
import collections as C, json, re, sys, zipfile
from pathlib import Path
import m6,m7
from receipt import geometry,norm
Q={'merchant':m6.MERCHANT,'receipt_id':'what is the receipt number for this receipt?',
   'date':'what is the transactiondate for this receipt?'}
DATE=re.compile(r'(?<![\d])(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{2,4})(?![\d])')
ID=re.compile(r'(?<![\w])(?:[a-z]*[-/]?)?\d{2,}(?:[-/]\d+)*(?![\w])',re.I)
CUE=re.compile(r'(?:\breceipt\b|\binvoice\b|\bbill\b|\btransaction\b|فاتورة|ايصال|إيصال|رقم)',re.I)
NA={'not available','n/a','none','unknown','not applicable',''}
def basic(s):return norm(m6.digits(s)) if isinstance(s,str) else ''
def merchant(s):return m6.merchant_key(s)
def rid(s):
 t=basic(s)
 if t in NA:return ''
 t=re.sub(r'^(?:receipt|invoice|bill)\s*(?:no\.?|number|#|:)\s*','',t)
 t=t.strip('#: ')
 return t if ID.fullmatch(t) else ''
def date(s):
 t=basic(s)
 if not DATE.fullmatch(t):return ''
 bits=re.split(r'[-./]',t)
 # Preserve date order rather than guessing an ambiguous month/day convention.
 y=int(bits[0] if len(bits[0])==4 else bits[-1]);a,b=map(int,bits[1:] if len(bits[0])==4 else bits[:2])
 if not (1<=a<=31 and 1<=b<=31 and min(a,b)<=12 and (len(bits[0])==4 or len(bits[-1]) in (2,4))):return ''
 return '/'.join(str(int(x)) for x in bits)
NORMAL={'merchant':merchant,'receipt_id':rid,'date':date}
def candidates(record):
 result={f:{} for f in Q}
 def put(f,s,weight):
  x=NORMAL[f](s)
  if x:result[f][x]=max(result[f].get(x,0.),weight)
 for name,v in record['views'].items():
  rr=geometry(v['words']);lines=[' '.join(t[0] for t in r) for r in rr]
  for i,line in enumerate(lines):
   top=1-i/max(1,len(lines));alt=' '.join(t[0] for t in rr[i][::-1])
   for txt in {line,alt}:
    txt=basic(txt)
    for match in DATE.finditer(txt.replace(' / ','/').replace(' - ','-').replace(' . ','.')):
     put('date',match.group(),.55+.35*top)
    if CUE.search(txt) and not DATE.search(txt):
     for match in ID.finditer(txt):
      put('receipt_id',match.group(),.55+.35*top)
   if i>=6:continue
   if re.search(r'[a-z\u0600-\u06ff]',line,re.I) and len(line)<=100:
    put('merchant',line,.9-.08*i);put('merchant',alt,.86-.08*i)
    if i+1<min(6,len(lines)):
     put('merchant',line+' '+lines[i+1],.65-.05*i)
 return result
def canonical_targets(folder):
 p=folder/'test_label.zip';assert m6.sha_file(p)==m6.SHA[p.name]
 out={};audit=C.Counter()
 with zipfile.ZipFile(p) as z:
  for member in z.infolist():
   if not member.filename.endswith('.json'):continue
   h=C.defaultdict(list)
   for r in json.loads(z.read(member)):
    if r['source']=='Human':h[norm(r['question'])].append(r['answer'])
   target={}
   for f,q in Q.items():
    vv=h[q];value=NORMAL[f](vv[0]) if len(vv)==1 else ''
    target[f]=value or None
    audit[f+':valid']+=bool(value);audit[f+':na']+=len(vv)==1 and basic(vv[0]) in NA
    audit[f+':unparsed']+=not value and not(len(vv)==1 and basic(vv[0]) in NA)
   out[m6.H(Path(member.filename).stem)]=target
 return out,audit
def run(folder,private):
 targets,audit=canonical_targets(folder);records=json.loads((private/'transfer.json').read_text())
 assert len(records)==24 and len({r['key'] for r in records})==24
 counters={f:C.Counter() for f in Q}
 for r in records:
  t=targets[r['key']];pr=candidates(r)
  for f,c in counters.items():
   g=t[f];choices=pr[f];v=max(choices,key=lambda k:(choices[k],k),default=None)
   c['labeled']+=g is not None;c['reach']+=g is not None and g in choices;c['accepted']+=v is not None
   c['correct']+=v is not None and v==g;c['wrong_present']+=v is not None and g is not None and v!=g
   c['unlabeled_output']+=v is not None and g is None
 return dict(n=len(records),source_question_audit=audit,header_fields={f:dict(c,f1=2*c['correct']/max(1,c['accepted']+c['labeled'])) for f,c in counters.items()},
  normalization='case/punctuation-insensitive merchant, strict numeric/alphanumeric receipt ID incl leading zeros, ordered numeric date components, no ambiguous calendar-order conversion',
  transfer_seal=json.loads((private/'transfer-seal.json').read_text()),limitations='heuristic diagnostic only; header candidates from same actual bilingual OCR, no field training or reference-model comparison')
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),sort_keys=True,indent=2))
