"""Local-only CORU item-title KIE. No fit, lookup of labels, raw export, or production change."""
import collections as C,csv,hashlib,json,re,sys,unicodedata,time
from decimal import Decimal,InvalidOperation
from pathlib import Path
from dataclasses import dataclass
PIN="b032b74f26346da8c4c090d37079b51adbadcb6d"
HASHES={"train":"e48ba80ff9cac0e024bf61fde9ff24ecf8b1e2fe3836065839df880af79c3bb9","val":"f2e118e5830f46984394a37dc1d75e5d3c9fc441aac2189f1c00a7039d1b32fb","test":"792513e8d20a00cb4b89c56550ff1cdae5ac1596200f4567f87d82f5b31a81b8"}
FIELDS=["Brand","Weight","Number of units","Size of units","Price","T.Price","Pack","Unit"]
FIELD_SCHEMA=["Item_Name","class"]+FIELDS
MODES=("naive","role","role_default","strict")
def sha(b):return hashlib.sha256(b).hexdigest()
def dg(x):return sha(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())
def fold_char(c):
    out=""
    normalized=unicodedata.normalize("NFKC",c).casefold()
    # Fraction glyph expansions are not decimal values; leave intact rather than split.
    if "\u2044" in normalized:return c
    for x in normalized:
        if x.isdecimal():out+=str(unicodedata.decimal(x))
        elif x=="\u066b":out+="."
        elif x=="\u066c":out+=","
        elif x in "أإآٱ":out+="ا"
        elif x=="ى":out+="ي"
        elif x=="ـ" or unicodedata.category(x) in ("Mn","Cf"):continue
        else:out+=x
    return out
def fold(s):return "".join(fold_char(c) for c in s)
def norm(s):return " ".join(unicodedata.normalize("NFKC",s).casefold().split())
class Text:
    def __init__(self,raw):
        self.raw=raw;self.s="";self.idx=[]
        for i,c in enumerate(raw):
            a=fold_char(c);self.s+=a;self.idx.extend([i]*len(a))
    def anchor(self,a,b):
        assert 0<=a<b<=len(self.s)
        i,j=self.idx[a],self.idx[b-1]+1
        assert fold(self.raw[i:j])==self.s[a:b]
        return (i,j)
@dataclass(frozen=True)
class Value:
    value:str
    status:str
    span:tuple|None
def evidence(t,a,b,value=None,status="explicit"):
    return Value(t.s[a:b] if value is None else str(value),status,t.anchor(a,b))
def default(v):return Value(str(v),"dataset_default",None)
# Fixed bilingual unit grammar; no lookup of source rows as an inference feature.
UNITS={
    "g":("g","gm","gr","gram","grams","جم","جرام","غ","غرام","جرم"),
    "kg":("kg","kgs","kilogram","كيلو","كيلوجرام","كجم","كغ"),
    "mg":("mg","milligram","مجم","ملجم","مغ"),
    "ml":("ml","milliliter","millilitre","مل","ملي","ملليلتر"),
    "l":("l","lt","liter","litre","liters","litres","لتر","لترات"),
    "cl":("cl","centiliter","سنتيلتر"),
    "oz":("oz","ounce","ounces","اوقية"),
    "lb":("lb","lbs","pound","pounds"),
}
# Single Arabic ج/ك are too ambiguous in invoice strings; score source aliases
# but never treat them as explicit mass evidence in the deployed-style variant.
SOURCE_UNITS={**UNITS,"g":UNITS["g"]+("ج",),"kg":UNITS["kg"]+("ك",)}
PACKS={
 "package":("pack","package","pkt","packet","عبوة","عبوه","عبوات"),
 "bag":("bag","sachet","كيس","اكياس","اكياسه"),
 "bottle":("bottle","زجاجة","زجاجه","زجاجات"),
 "box":("box","carton","علبة","علبه","علب","كرتون","كرتونه","صندوق"),
 "pacco":("pacco","باكو"),
 "can":("can","cans","كانز","كان"),
 "plastic":("plastic","بلاستيك"),
 "glass":("glass","زجاج"),
 "tube":("tube","انبوب","انبوبه"),
 "piece":("piece","pcs","pc","قطعة","قطعه","قطع"),
}
SIZES={"small":("small","sm","صغير","صغيره","صغيرة"),"medium":("medium","med","وسط","متوسط","متوسطة"),"large":("large","لارج","كبير","كبيره","كبيرة"),"xl":("xl","جامبو"),"xxl":("xxl",)}
def inv(d):return {fold(v):k for k,vs in d.items() for v in vs}
U=inv(UNITS);SU=inv(SOURCE_UNITS);P=inv(PACKS);SI=inv(SIZES)
def alts(d):return "(?:"+"|".join(re.escape(x) for x in sorted(d,key=lambda x:(-len(x),x)))+")"
N=r"\d+(?:[.]\d+)?";I=r"\d+"
# Explicit contiguous numeric+unit; Unicode letter boundary prevents partial unit match.
W=re.compile(r"(?<![\d.])(?P<num>"+N+r")\s*(?P<unit>"+alts(U)+r")(?![^\W\d_])")
WS=re.compile(r"(?<![\d.])(?P<num>"+N+r")\s*(?P<unit>"+alts(SU)+r")(?![^\W\d_])")
PACK_RE=re.compile(r"(?<![^\W\d_])"+alts(P)+r"(?![^\W\d_])")
SIZE_RE=re.compile(r"(?<![^\W\d_])"+alts(SI)+r"(?![^\W\d_])")
COUNT_TERMS=alts({fold(s):1 for s in ("pcs","pc","pieces","piece","units","unit","قطعة","قطعه","قطع","عدد","وحدة","وحده")})
Q_RE=[re.compile(r"(?<![\d.])(?P<q>"+I+r")\s*[x×*]\s*(?="+N+r"\s*"+alts(U)+r"(?![^\W\d_]))"),
      re.compile(r"(?<=[\w])\s*[x×*]\s*(?P<q>"+I+r")(?![\d.])"),
      re.compile(r"(?<![\d.])(?P<q>"+I+r")\s*"+COUNT_TERMS+r"(?![^\W\d_])"),
      re.compile(r"(?:pack\s+of|عدد|qty\s*[:=]?|quantity\s*[:=]?)\s*(?P<q>"+I+r")(?![\d.])")]
PRICE_RE=re.compile(r"(?<![^\W\d_])(?:unit\s+price|price|السعر|سعر)\s*[:=]?\s*(?P<n>"+N+r")(?![\d.])")
TOTAL_RE=re.compile(r"(?<![^\W\d_])(?:total\s+price|total|اجمالي|الاجمالي|المجموع)\s*[:=]?\s*(?P<n>"+N+r")(?![\d.])")
# Preserve full label span for explicit brand marker; generic first-token remains only a hypothesis.
BRAND_RE=re.compile(r"(?:^|\s)(?:brand|ماركة|ماركه|علامة)\s*[:=]\s*(?P<b>[^;,|]+?)(?=\s+"+N+r"\s*(?:"+alts(U)+r")|[;,|]|$)")
WORD=re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
NUMBER=re.compile(r"(?<![\d.])"+N+r"(?![\d.])")
def unique(xs):
    # Conflicting visible values are unknown, not arbitrary first choice.
    if not xs:return None
    if len({x.value for x in xs})!=1:return None
    return min(xs,key=lambda x:(x.span[0] if x.span else 10**9,x.span[1] if x.span else 10**9))
def decimal(s):
    try:
        x=Decimal(fold(s).replace(",",""))
        if not x.is_finite():return None
        return str(x.normalize()) if x else "0"
    except (InvalidOperation,ValueError):return None
def weight_value(num,unit):
    n=decimal(num);return None if n is None else n+unit
def canonical(field,s):
    if s is None or not norm(s):return None
    x=norm(fold(s))
    if field in ("Number of units","Price","T.Price"):return decimal(x) or x
    if field=="Unit":return SU.get(x,x)
    if field=="Pack":return P.get(x,x)
    if field=="Size of units":return SI.get(x,x)
    if field=="Weight":
        m=re.fullmatch(r"("+N+r")\s*("+alts(SU)+r")",x)
        if m:
            n=Decimal(m.group(1));u=SU[m.group(2)]
            factor={"kg":1000,"mg":Decimal(".001"),"l":1000,"cl":10}.get(u,1)
            target={"kg":"g","mg":"g","l":"ml","cl":"ml"}.get(u,u)
            return str((n*factor).normalize())+target
    return x
def distinct_num(xs):
    return unique(xs)
def detect(raw,mode):
    t=Text(raw);s=t.s;out={k:None for k in FIELDS}
    ws=list((WS if mode=="naive" else W).finditer(s))
    if mode=="naive":
        if ws:
            m=ws[0];status="explicit" if m.group("unit") in U else "hypothesis"
            out["Weight"]=evidence(t,*m.span(),s[m.start():m.end()].replace(" ",""),status);out["Unit"]=evidence(t,*m.span("unit"),status=status)
        num=NUMBER.search(s)
        if num:
            out["Number of units"]=evidence(t,*num.span(),status="hypothesis")
            out["Price"]=evidence(t,*num.span(),status="hypothesis")
        b=WORD.search(s)
        if b:out["Brand"]=evidence(t,*b.span(),status="hypothesis")
        p=PACK_RE.search(s);z=SIZE_RE.search(s)
        if p:out["Pack"]=evidence(t,*p.span(),P[p.group()])
        if z:out["Size of units"]=evidence(t,*z.span(),SI[z.group()])
        return out
    # Explicit weight matches; choose a value only if all candidates have same canonical dimension/amount.
    weight=[];units=[]
    for m in ws:
        rawv=s[m.start():m.end()].replace(" ","")
        weight.append(evidence(t,*m.span(),rawv));units.append(evidence(t,*m.span("unit")))
    if weight and len({canonical("Weight",x.value) for x in weight})==1:
        out["Weight"]=weight[0]
        # Unit must agree as expressed unit, not just equivalent amount.
        if len({canonical("Unit",x.value) for x in units})==1:out["Unit"]=units[0]
    qs=[];quantity_phrases=[]
    for i,rx in enumerate(Q_RE):
        for m in rx.finditer(s):
            a,b=m.span("q")
            # For reverse multiplier must have immediate prior weight, not SKU code.
            if i==1 and not any(s[w.end():m.start()].strip()=="" for w in ws if w.end()<=m.start()):continue
            if any(a<w.end() and w.start()<b for w in ws):continue
            if a and s[a-1].isdigit():continue
            if int(m.group("q"))>0:
                qs.append(evidence(t,a,b,decimal(m.group("q"))))
                if i==2:quantity_phrases.append(m.span())
    out["Number of units"]=unique(qs)
    ps=[evidence(t,*m.span(),P[m.group()]) for m in PACK_RE.finditer(s)
        if not (P[m.group()]=="piece" and any(m.start()<b and a<m.end() for a,b in quantity_phrases))]
    zs=[evidence(t,*m.span(),SI[m.group()]) for m in SIZE_RE.finditer(s)]
    out["Pack"]=unique(ps);out["Size of units"]=unique(zs)
    totals=list(TOTAL_RE.finditer(s));prices=[]
    for m in PRICE_RE.finditer(s):
        if any(m.start()<x.end() and x.start()<m.end() for x in totals):continue
        prices.append(m)
    out["Price"]=unique([evidence(t,*m.span("n"),decimal(m.group("n"))) for m in prices])
    out["T.Price"]=unique([evidence(t,*m.span("n"),decimal(m.group("n"))) for m in totals])
    brand=BRAND_RE.search(s)
    if brand:
        a,b=brand.span("b");out["Brand"]=evidence(t,a,b,s[a:b].strip())
    elif mode!="strict":
        # Do not claim a brand from a title; return a review-only candidate.
        b=WORD.search(s)
        if b and b.group() not in U and b.group() not in P and b.group() not in SI:
            out["Brand"]=evidence(t,*b.span(),status="hypothesis")
    if mode=="role_default":
        # Predict source convention only, labelled as unobserved default, not real receipt fact.
        if out["Number of units"] is None and not qs:out["Number of units"]=default("1")
        if out["Pack"] is None and not ps:out["Pack"]=default("package")
    return out
def actual_surface(v,raw):
    if v is None:return None
    if v.span is None:return v.value
    a,b=v.span;return raw[a:b]
def validate_evidence(raw,out):
    for f,v in out.items():
        if v is None:continue
        assert v.status in ("explicit","hypothesis","dataset_default")
        if v.span is None:assert v.status=="dataset_default"
        else:
            a,b=v.span;assert 0<=a<b<=len(raw) and raw[a:b].strip()
            assert v.status!="dataset_default"
def load(root):
    by={}
    for k,h in HASHES.items():
        p=root/(k+".csv");assert sha(p.read_bytes())==h
        with p.open(encoding="utf-8-sig") as f:
            r=csv.DictReader(f);assert r.fieldnames==FIELD_SCHEMA;by[k]=list(r)
    assert [len(by[k]) for k in ("train","val","test")]==[7000,1500,1500]
    return by
def masked(s):
    x=fold(s)
    return " ".join(re.findall(r"[^\W\d_]+|#",re.sub(r"\d+(?:[.,]\d+)?","#",x)))
def source_split(by):
    seen={norm(r["Item_Name"]) for k in ("train","val") for r in by[k]}
    smasked={masked(r["Item_Name"]) for k in ("train","val") for r in by[k]}
    groups=C.defaultdict(list);all_labels=C.defaultdict(set)
    for k,rs in by.items():
        for r in rs:
            n=norm(r["Item_Name"]);all_labels[n].add(tuple(norm(r[f]) for f in FIELDS))
            if k=="test":groups[n].append(r)
    exact=[];excluded_overlap=0;excluded_conflict=0;duplicates=0
    for n,rs in sorted(groups.items()):
        if n in seen:excluded_overlap+=len(rs);continue
        if len(all_labels[n])!=1:excluded_conflict+=len(rs);continue
        exact.append(rs[0]);duplicates+=len(rs)-1
    # Templated numeric substitutions can still leak across names. This subset is distinct
    # from exact name grouping, not verified independent merchant or receipt families.
    strict=[r for r in exact if masked(r["Item_Name"]) not in smasked]
    mcounts=C.Counter(masked(r["Item_Name"]) for r in strict)
    return exact,strict,dict(test_rows=len(by["test"]),exact_overlap_rows=excluded_overlap,
            conflict_rows=excluded_conflict,duplicate_rows=duplicates,exact_unique_rows=len(exact),
            masked_overlap_rows=len(exact)-len(strict),masked_unique_rows=len(strict),masked_groups=len(mcounts),
            exact_selection=dg([norm(r["Item_Name"]) for r in exact]),strict_selection=dg([norm(r["Item_Name"]) for r in strict]))
def score(rows,mode):
    fstats={f:C.Counter() for f in FIELDS};all_exact=0;all_present_exact=0;statuses=C.Counter();times=[];quantity=C.defaultdict(C.Counter)
    for r in rows:
        raw=r["Item_Name"];a=time.perf_counter();pred=detect(raw,mode);times.append((time.perf_counter()-a)*1000);validate_evidence(raw,pred)
        matches=[];has=False;pres=[]
        for f in FIELDS:
            g=canonical(f,r[f]);v=pred[f];p=canonical(f,v.value) if v else None
            c=fstats[f];c["rows"]+=1;c["gold_present"]+=g is not None;c["pred_present"]+=p is not None;has|=g is not None
            c["exact_all"]+=p==g;c["tp"]+=p is not None and p==g
            c["fp"]+=p is not None and p!=g;c["fn"]+=g is not None and p!=g
            rawp=norm(actual_surface(v,raw)) if v else None;rawg=norm(r[f]) or None
            c["raw_exact"]+=rawp==rawg
            if v:
                c[v.status]+=1;c[v.status+"_correct"]+=p==g;statuses[v.status]+=1
            if f=="Number of units":
                qc=quantity["absent" if g is None else "one" if g=="1" else "nonone"]
                qc["n"]+=1;qc["pred"]+=p is not None;qc["correct"]+=p==g
                if v:qc[v.status]+=1;qc[v.status+"_correct"]+=p==g
            matches.append(p==g)
            if g is not None:pres.append(p==g)
        all_exact+=all(matches)
        all_present_exact+=bool(has and all(pres))
    fields={}
    for f,c in fstats.items():
        d=dict(c);tp=c["tp"];fp=c["fp"];fn=c["fn"]
        d.update(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),all_accuracy=c["exact_all"]/max(1,c["rows"]),
                 raw_accuracy=c["raw_exact"]/max(1,c["rows"]))
        fields[f]=d
    triplet=["Brand","Weight","Number of units"]
    return dict(rows=len(rows),fields=fields,macro_f1=sum(x["f1"] for x in fields.values())/len(FIELDS),
                primary_triplet_macro_f1=sum(fields[f]["f1"] for f in triplet)/3,all_eight_exact=all_exact,
                all_present_exact=all_present_exact,statuses=dict(statuses),quantity_breakdown={k:dict(v) for k,v in quantity.items()}),dict(mean_ms=sum(times)/max(1,len(times)),p95_ms=sorted(times)[max(0,int(len(times)*.95)-1)] if times else 0)
def main(root):
    by=load(root);exact,strict,seal=source_split(by);result=dict(source_pin=PIN,source_hashes=HASHES,seal=seal,results={},note="No learned source model. Group by exact normalized title, then numeric-masked title sensitivity. Canonical alias/metric scoring, raw source-span accuracy separately. Historical paper metric not matched.")
    timing={}
    for subset,rows in (("exact",exact),("masked",strict)):
        result["results"][subset]={};timing[subset]={}
        for mode in MODES:
            result["results"][subset][mode],timing[subset][mode]=score(rows,mode)
    return result,timing
if __name__=="__main__":
    a,t=main(Path(sys.argv[1]));print(json.dumps(a,sort_keys=True,indent=2))
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(t,sort_keys=True,indent=2))
