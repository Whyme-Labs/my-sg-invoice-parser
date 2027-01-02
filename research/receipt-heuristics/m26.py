"""Synthetic-only learned span-role ranking; WDC and CORU are evaluation only."""
import collections as C, hashlib, json, math, random, re, sys, unicodedata
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
import m25
FIELDS=("Brand","Weight","Number of units")
PIN="66a4cfd75087353d05471ae452a1a4a1fc9075af"
HASHES={"test.jsonl":"61e4aaf5dfd773f532e7c44df93867d6887fdae80b957b3b2e482d0381a2f8ea","train_1.0.jsonl":"7694786a0c35a2e5660cbc669a3834d2699d240f1fece0e4dff6d0a42ebf294d"}
# These authored constructions precede source evaluation. Brand strings are fictitious.
EN=(
"{b} {p} {w} {q} pcs", "{b} {p} {q} x {w}", "{p} by {b}; {w}; pack of {q}",
"brand: {b}; {p}; size {w}; quantity {q}", "{b} - {p} - {w} x {q}",
"{p} / {b} / {q} pieces / {w}", "{w} {p} from {b} ({q} units)",
"{q} pack {b} {p}, {w}", "{b} {p} code {d} | {w} | {q} pcs",
"{b} {p} {w} unit price {d}", "{p} {w} {q} pcs", "{b} {p} model {d}", 
"{b} {p}, {w}, {q}-pack", "{p} ({b}) {w} ; qty {q}", "{q}x{w} - {b} {p}",
"{p} brand: {b}; total {d}; {w} each, {q} units", "{b} {p} {w} each ({q} count)",
"{p} | size {w} | pack of {q} | brand: {b}", "{b} {p}; {w}", "{p} code {d}",
"{b} {p}, {q} per case, {w}", "{p} / brand: {b} / {w} / {q} pcs",
"{b} {p} {w} - case of {q}", "{p} by {b} {q} x {w} SKU {d}",
"{w} {p} ({b}), {q} pcs", "qty: {q} {p} {w}; brand: {b}", "{b} {p} model {d} {q} pieces",
"{p} {w} {q} units", "{b} {p} {w} - total {d}", "{p} {d} mm",
)
AR=(
"{b} {p} {w} عدد {q}", "{b} {p} {q} x {w}", "{p} من {b} ؛ {w} ؛ عدد {q}",
"ماركة: {b}; {p}; {w}; عدد {q}", "{b} - {p} - {w} x {q}",
"{p} / {b} / {q} قطع / {w}", "{w} {p} من {b} ({q} وحدات)",
"{q} قطع {b} {p} ، {w}", "{b} {p} كود {d} | {w} | {q} قطع",
"{b} {p} {w} سعر {d}", "{p} {w} {q} قطع", "{b} {p} كود {d}",
"{b} {p} ، {w} ، عدد {q}", "{p} ({b}) {w} ؛ عدد {q}", "{q}x{w} - {b} {p}",
"{p} ماركة: {b}; المجموع {d}; {w} ، {q} قطع", "{b} {p} {w} ({q} قطع)",
"{p} | {w} | عدد {q} | ماركة: {b}", "{b} {p}; {w}", "{p} كود {d}",
"{b} {p} ، عدد {q} ، {w}", "{p} / ماركة: {b} / {w} / {q} قطع",
"{b} {p} {w} - عدد {q}", "{p} من {b} {q} x {w} كود {d}",
"{w} {p} ({b}) ، {q} قطع", "عدد {q} {p} {w}; ماركة: {b}", "{b} {p} كود {d} {q} قطع",
"{p} {w} {q} قطع", "{b} {p} {w} - المجموع {d}", "{p} {d} مم",
)
PRODUCTS=[("rice crackers","sparkling juice","herbal tea","choco biscuits","oat flakes","paper clips"),
("tomato paste","whole almonds","fruit jam","coffee beans","hand soap","note pads"),
("dried figs","coconut water","mint candy","wheat flour","dish soap","index cards")]
ARP=[("شاي اخضر","بسكويت","عصير فواكه","ارز بسمتي","حليب بودرة"),("زيت زيتون","قهوة","معكرونة","صابون","مربى"),("تمر","ماء جوز","شوكولاتة","طحين","مناديل")]
BRANDS=[("Zorvella","Nivora Labs","Frondex","Aruvo","Mellix","Virel Nest"),("Kavelo","Pruvia Leaf","Solvani","Tavex"),("Jorvex","Ulniva Grove","Pexora","Norell Finch")]
ARB=[("زيروفا","نيفورا","فروين ديكس","اروفا"),("كافيلو","بروفيا ورق","سولفاني"),("جورفكس","النورافا","بيكسورا نهر")]
PACK=re.compile(r"\b(?:pack|case|box|bag|carton|count|ct|pcs?|pieces?|units?|quantity|qty|each|per|dozen)\b|عدد|قطع|وحدة|وحدات|عبوات|كرتون",re.I)
BR=re.compile(r"\b(?:brand|by|from|maker|manufacturer)\b|ماركة|ماركه|من",re.I)
PRICE=re.compile(r"\b(?:price|total|sku|model|code|item|ref)\b|سعر|المجموع|كود",re.I)
U={**m25.SU,"fl oz":"floz","fl. oz":"floz","fl.oz":"floz","fluid ounce":"floz","fluid ounces":"floz","ounces":"oz","pounds":"lb"}
W=re.compile(r"(?<![\d.])(?P<num>"+m25.N+r")\s*[- ]?\s*(?P<unit>"+m25.alts(U)+r")(?![^\W\d_])")
NUM=re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
WORD=re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
@dataclass(frozen=True)
class Cand:
    field:str
    value:str
    a:int
    b:int
    raw:str
def extract(raw):
    t=m25.Text(raw);s=t.s;out={f:[] for f in FIELDS}
    def add(field,value,a,b):
        x,y=t.anchor(a,b);out[field].append(Cand(field,value,x,y,raw[x:y]))
    for m in W.finditer(s):
        add("Weight",m25.canonical("Weight",m.group("num")+U[m.group("unit")]),*m.span())
    for m in NUM.finditer(s):
        if "." not in m.group() and int(m.group())>0 and len(m.group())<=5:
            add("Number of units",m25.decimal(m.group()),*m.span())
    ws=list(WORD.finditer(s))
    for i,a in enumerate(ws):
        for j in range(i,min(i+4,len(ws))):
            b=ws[j]
            if j>i and not s[ws[j-1].end():b.start()].isspace():break
            add("Brand",m25.norm(s[a.start():b.end()]),a.start(),b.end())
    return out
def layout(raw,c):
    left=m25.fold(raw[:c.a]);right=m25.fold(raw[c.b:]);v=m25.fold(c.raw)
    tail=left[-28:];head=right[:28]
    x={"len":len(v),"words":len(v.split()),"pos":c.a/max(1,len(raw)),"end":(len(raw)-c.b)/max(1,len(raw)),
       "first":not left.strip(),"last":not right.strip(),"title":c.raw.istitle(),"upper":c.raw.isupper(),
       "upper_frac":sum(z.isupper() for z in c.raw)/max(1,len(c.raw)),
       "arabic":any("\u0600"<=z<="\u06ff" for z in v),
       "left_sep":bool(re.search(r"[;|/,(::-]\s*$",tail)),"right_sep":bool(re.match(r"\s*[;|/),:-]",head)),
       "left_brand":bool(re.search(BR.pattern+r"\s*[:=]?\s*$",tail)),"right_brand":bool(BR.match(head.strip())),
       "left_pack":bool(re.search(PACK.pattern+r"\s*[:=]?\s*$",tail)),"right_pack":bool(PACK.match(head.strip(" -:="))),
       "left_price":bool(re.search(PRICE.pattern+r"\s*[:=]?\s*$",tail)),"right_price":bool(PRICE.match(head.strip())),
       "span_marker":bool(PACK.search(v) or BR.search(v) or PRICE.search(v)),
       "left_number":bool(re.search(r"\d\s*$",tail)),"right_number":bool(re.match(r"\s*\d",head)),
       "left_mult":bool(re.search(r"[x×*]\s*$",tail)),"right_mult":bool(re.match(r"\s*[x×*]",head)),
       "right_weight":bool(re.match(r"\s*[- ]?\s*"+m25.alts(U)+r"(?![^\W\d_])",head)),
       "left_alnum":bool(left and left[-1].isalnum()),"right_alnum":bool(right and right[0].isalnum()),
       "left_close_weight":bool(list(W.finditer(tail)) and not tail[list(W.finditer(tail))[-1].end():].strip(" x×*")),
       "short_ar_unit":bool(re.search(r"[\d ](?:ج|ك)$",v)),
       "currency":bool(re.search(r"[$€£]\s*$",tail)),"null":False}
    return x
def normbrand(s):return m25.norm(m25.fold(s))
def gen(split):
    idx={"train":(0,12,0),"cal":(12,20,1),"test":(20,30,2)}[split]
    rng=random.Random(2600+idx[2]);result=[]
    for lang,templates,bs,ps,units in [("EN",EN,BRANDS,PRODUCTS,("g","kg","ml","oz","lb")),("AR",AR,ARB,ARP,("جم","كجم","مل","ج","ك"))]:
        for ti in range(idx[0],idx[1]):
            for r in range(24):
                b=rng.choice(bs[idx[2]]);p=rng.choice(ps[idx[2]])
                u=rng.choice(units);n=str(rng.choice((25,50,125,250,500,750,1000,2,3,4)))
                q=str(rng.randrange(2,25));d=str(rng.randrange(100,900));w=n+rng.choice((""," ","-"))+u
                if lang=="EN" and r%3==0:b=b.upper()
                if lang=="EN" and r%3==1:b=b.lower()
                if lang=="AR" and r%3==0:
                    # Unicode digit shift; label normalization remains exact.
                    trans=str.maketrans("0123456789","٠١٢٣٤٥٦٧٨٩");w=w.translate(trans);q=q.translate(trans);d=d.translate(trans)
                t=templates[ti];raw=t.format(b=b,p=p,w=w,q=q,d=d)
                # Labels reflect semantic presence; no absent-field defaults.
                g={"Brand":{normbrand(b)} if "{b}" in t else set(),
                   "Weight":{m25.canonical("Weight",n+U[m25.fold(u)])} if "{w}" in t else set(),
                   "Number of units":{m25.decimal(q)} if "{q}" in t else set()}
                result.append((f"{lang}:{ti}",raw,g))
    return result
def fit(rows):
    models={}
    for f in FIELDS:
        X=[];y=[];weights=[]
        for _,raw,g in rows:
            cs=extract(raw)[f]
            for c in cs:X.append(layout(raw,c));y.append(int(c.value in g[f]));weights.append(1/max(1,len(cs)))
            X.append({"null":True});y.append(int(not g[f]));weights.append(1.)
        vec=DictVectorizer(sparse=False);a=vec.fit_transform(X)
        clf=LogisticRegression(C=6,max_iter=1000,class_weight="balanced",random_state=260).fit(a,y,sample_weight=weights)
        models[f]=(vec,clf)
    return models
def pred(raw,models):
    cs=extract(raw);out={}
    for f,(vec,clf) in models.items():
        c=cs[f]+[None];X=[layout(raw,z) if z is not None else {"null":True} for z in c]
        p=clf.predict_proba(vec.transform(X))[:,1];ix=int(np.argmax(p));out[f]=(c[ix],float(p[ix]),float(p[ix]-np.partition(p,-2)[-2]) if len(p)>1 else 1.)
    return out,cs
def baseline(raw,mode):
    out=m25.detect(raw,mode)
    return {f:m25.canonical(f,out[f].value) if out[f] is not None else None for f in FIELDS}
def stats(rows,models,cut=0):
    meters={m:{f:C.Counter() for f in FIELDS} for m in ("naive","role","strict","learned","selective","oracle")}
    group=C.defaultdict(C.Counter)
    exact=C.Counter()
    for family,raw,g in rows:
        p,cs=pred(raw,models)
        results={m:baseline(raw,m) for m in ("naive","role","strict")}
        results["learned"]={f:p[f][0].value if p[f][0] else None for f in FIELDS}
        results["selective"]={f:p[f][0].value if p[f][0] and p[f][1]>=cut else None for f in FIELDS}
        results["oracle"]={f:next((c.value for c in cs[f] if c.value in g.get(f,set())),None) for f in FIELDS}
        for m,pr in results.items():
            ok=True
            for f,a in pr.items():
                if f not in g:continue
                b=g[f];good=a in b if a is not None else not b
                z=meters[m][f];z["n"]+=1;z["positive"]+=bool(b);z["predicted"]+=a is not None
                z["correct_positive"]+=bool(a is not None and good);z["exact"]+=good;z["wrong_positive"]+=bool(a is not None and not good)
                if m=="selective" and a is not None:
                    group[family]["accepted"]+=1;group[family]["wrong"]+=not good
                ok &= good
            exact[m]+=ok
    def summary(z):
        n=z["n"];p=z["predicted"];g=z["positive"];tp=z["correct_positive"]
        return {**dict(z),"f1":2*tp/(p+g) if p+g else None,"precision":tp/p if p else None,"recall":tp/g if g else None,"accuracy":z["exact"]/n if n else None}
    return {"rows":len(rows),"families":len(set(x[0] for x in rows)),
            "results":{m:{f:summary(z) for f,z in fs.items()} for m,fs in meters.items()},"exact_record":dict(exact),
            "selective_groups":len(group),"wrong_groups":sum(bool(z["wrong"]) for z in group.values())}
def set_wdc(f,vals):
    g=set()
    for v in vals:
        if f=="Brand":g.add(normbrand(v))
        elif f=="Weight":
            ms=list(W.finditer(m25.fold(v)))
            if len(ms)==1:g.add(m25.canonical("Weight",ms[0].group("num")+U[ms[0].group("unit")]))
        else:
            nums=NUM.findall(m25.fold(v))
            if len(nums)==1 and "." not in nums[0]:g.add(m25.decimal(nums[0]))
    return g
def wdc(root):
    sets={}
    for n,h in HASHES.items():
        b=(root/n).read_bytes();assert m25.sha(b)==h;sets[n]=[json.loads(l) for l in b.splitlines()]
    train=sets["train_1.0.jsonl"];test=sets["test.jsonl"]
    ids={x["cluster_id"] for x in train};titles={normbrand(x["input_title"]) for x in train}
    rows=[];counts=C.Counter()
    for x in test:
        if x["category"] not in ("Office Products","Grocery And Gourmet Food"):continue
        counts["eligible"]+=1
        if x["cluster_id"] in ids:counts["cluster_exclude"]+=1;continue
        if normbrand(x["input_title"]) in titles:counts["title_exclude"]+=1;continue
        g={}
        for f,key in zip(FIELDS,("Brand","Size/Weight","Pack Quantity")):
            obj=x["target_scores"].get(key)
            if obj is None:continue
            vv=[v for v,a in obj.items() if isinstance(a,dict) and 0 in a.get("pid",[])]
            gold=set_wdc(f,vv)
            if vv and not gold:counts[f+" unnormalizable"]+=1;continue
            g[f]=gold
        if g:rows.append((str(x["cluster_id"]),x["input_title"],g))
    return rows,dict(counts)
def coru(root):
    # Match M25's exact title and numeric-masked cohorts; same exposed source.
    exact,strict,audit=m25.source_split(m25.load(root))
    def rows(xs,group):
        return [(group(x["Item_Name"]),x["Item_Name"],
                 {f:{m25.canonical(f,x[f])} if m25.canonical(f,x[f]) is not None else set() for f in FIELDS}) for x in xs]
    return rows(exact,m25.norm),rows(strict,m25.masked),audit
def run(wroot,croot=None):
    train,cal,test=map(gen,("train","cal","test"))
    assert not ({x[1] for x in train}&{x[1] for x in test})
    assert not ({x[0] for x in train}&{x[0] for x in test})
    models=fit(train)
    # Gate frozen solely on calibration groups, with upper bound for zero errors.
    gates={}
    for cut in (.5,.75,.85,.9,.95,.98,.99):
        z=stats(cal,models,cut);n=z["selective_groups"];err=z["wrong_groups"]
        gates[str(cut)]={"n_groups":n,"wrong_groups":err,"zero_error_upper":1-.05**(1/n) if n and not err else None,
                        "accepted":sum(r.get("predicted",0) for r in z["results"]["selective"].values())}
    # Can't pass five percent with this group count even if nothing wrong.
    cut=next((float(k) for k,v in gates.items() if v["zero_error_upper"] is not None and v["zero_error_upper"]<=.05),1.01)
    wr,audit=wdc(wroot)
    out={"source_pin":PIN,"hashes":HASHES,"fit_rows":len(train),"fit_families":len(set(x[0] for x in train)),
         "model_numeric_bytes":sum(c.coef_.nbytes+c.intercept_.nbytes for _,c in models.values()),
         "calibration_gates":gates,"qualified_threshold":cut,"synthetic_test":stats(test,models,cut),
         "wdc":stats(wr,models,cut),"wdc_audit":audit,
         "wdc_seal":m25.dg([(a,m25.sha(b.encode()),{f:sorted(v) for f,v in g.items()}) for a,b,g in wr])}
    if croot:
        exact,strict,audit=coru(croot)
        out["coru_retrospective"]=stats(exact,models,cut)
        out["coru_masked"]=stats(strict,models,cut)
        out["coru_audit"]=audit
    return out
if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None),sort_keys=True,indent=2))
