"""Local numeric receipt extraction from geometry + transcribed words. No neural model, no cloud calls."""
import re,math,unicodedata
from collections import defaultdict
from decimal import Decimal,InvalidOperation
FIELDS=('total_price','subtotal_price','tax_price','cashprice','changeprice')
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def amount(s):
    s=norm(s).replace(' ','')
    s=re.sub(r'^(?:rp|rm|sgd|idr|myr|s\$|\$)','',s)
    if not re.fullmatch(r'-?\d+(?:[,.]\d+)*',s):return None
    # Both Indonesian and English grouping; final two digits interpreted as fractional.
    # This is a representation assumption, not an inferred tax rate.
    if ',' in s or '.' in s:
        p=max(s.rfind(','),s.rfind('.'))
        if len(s)-p-1==2:s=re.sub('[,.]','',s[:p])+'.'+s[p+1:]
        elif all(len(v)==3 for v in re.split('[,.]',s)[1:]):s=re.sub('[,.]','',s)
        else:return None
    try: return int(Decimal(s)*100)
    except (InvalidOperation,ValueError):return None
def geometry(words):
    """Accept only plain text and axis-aligned boxes. No row_id/is_key/category/group_id."""
    if not words: return []
    w=[(norm(x['text']),float(x['x1']),float(x['y1']),float(x['x2']),float(x['y2'])) for x in words if x['text'].strip()]
    heights=sorted(max(1,t[4]-t[2]) for t in w);tol=max(1,heights[len(heights)//2]*.55)
    rows=[]
    for t in sorted(w,key=lambda t:((t[2]+t[4])/2,t[1])):
        center=(t[2]+t[4])/2
        if rows and abs(center-rows[-1][0])<=tol:rows[-1][1].append(t)
        else:rows.append((center,[t]))
    return [sorted(r,key=lambda t:t[1]) for _,r in rows]
def candidates(words,size):
    rows=geometry(words); out=[]
    width,height=size
    for i,row in enumerate(rows):
        for j,t in enumerate(row):
            a=amount(t[0])
            if a is None:continue
            ctx=[x[0] for k,x in enumerate(row) if k!=j]
            before=[x[0] for x in rows[i-1]] if i else []
            after=[x[0] for x in rows[i+1]] if i+1<len(rows) else []
            out.append(dict(value=a,row=i,j=j,raw=t[0],x=(t[1]+t[3])/2/max(1,width),y=(t[2]+t[4])/2/max(1,height),
                            row_frac=i/max(1,len(rows)-1),ctx=ctx,before=before,after=after,box=t[1:]))
    return out
def lexical(c,field):
    txt=' '.join(c['ctx']); txt=re.sub(r'[^a-z\s]',' ',txt)
    keys={'total_price':('total','grand total','jumlah','amount','bayar','tagihan'),
          'subtotal_price':('subtotal','sub total','sub-total','jumlah'),
          'tax_price':('tax','pajak','ppn','pb1','gst','sst'),
          'cashprice':('cash','tunai','uang','bayar','payment'),
          'changeprice':('change','kembali','kembalian')}
    return max((len(k.split()) for k in keys[field] if re.search(r'\b'+re.escape(k)+r'\b',txt)),default=0)
def baseline(cs,field):
    if not cs:return None
    cand=[x for x in cs if lexical(x,field)>0]
    if field=='total_price':
        cand=[x for x in cand if not re.search(r'\b(subtotal|sub total|change|kembali|cash|tunai|tax|pajak)\b',' '.join(x['ctx']))]
        return max(cand or cs,key=lambda x:(lexical(x,field),x['value'],x['row']))['value']
    if not cand:return None
    return max(cand,key=lambda x:(lexical(x,field),x['x'],x['row']))['value']
def features(c,cs,rich):
    f={}
    for k in ('ctx','before','after') if rich else ('ctx',):
        txt=' '.join(c[k])
        tok=re.findall(r'[a-z]+',txt)
        for w in tok:f[k+':'+w]=1.
        for a,b in zip(tok,tok[1:]):f[k+':'+a+'_'+b]=1.
    for field in FIELDS:f['cue:'+field]=lexical(c,field)
    if rich:
        f.update(x=c['x'],y=c['y'],row_frac=c['row_frac'],log_amount=math.log1p(abs(c['value']))/20,
                 rank= sum(x['value']<c['value'] for x in cs)/max(1,len(cs)),
                 value_repeat=sum(x['value']==c['value'] for x in cs)/max(1,len(cs)),
                 on_right=float(c['x']>.5),row_numeric_count=sum(x['row']==c['row'] for x in cs)/max(1,len(cs)))
        # Arithmetic evidence only uses printed candidates. It is a feature, not proof;
        # do not derive a missing total or invent a tax.
        vals={x['value'] for x in cs if x['value']>0}
        v=c['value'];f['has_sum']=float(any(v-x in vals and v-x>0 for x in vals))
        f['has_difference']=float(any(x-v in vals and x-v>0 for x in vals))
        for other in FIELDS:
            match=[x for x in cs if lexical(x,other) and x['row']!=c['row']]
            f['dist:'+other]=min((abs(x['row']-c['row']) for x in match),default=10)/10
    return f
