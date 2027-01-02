"""Learn item brand boundaries from CC0 catalog vocabulary, synthetic compositions only."""
import collections as C,json,math,random,re,sys
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import m25,m26
USDA={
"crackers":"a7ebaf2178c3377ba557d60bcf1bf532d51baa9dc24fb646ff74199401cb3e91",
"juice":"631e6b9450a5bc280f9b986db5eaa3c46394e54f752f011c7a3fad4cb8b6dc16",
"tea":"2e20756af532952f712c54801a5acffb919809a8e6134a9c3e0ec66e97d8de76",
"pasta":"58ec07d650acc346fc0451faa0807d1cf342ab8651ef01106a76a50b2914fa98",
"biscuits":"3874b4dd0c89467cadcc9a99e1452e15de8beace073a9e4703feec2266a1c4b5",
"cereal":"6e91f77e069c7fedfbe9562a24a3589ef8f36da40f243a54395bf796b91260b4",
"sauce":"93640052631633f56abc0f368823da16840dab910ea3e011d1beb0785e2ac891"}
EXT={"oa-mine-test.jsonl":"36fa25fae436de9b36e41203aca1162e0b062d8da489045e60459877deb74f29",
"oa-mine-train.jsonl":"df04c9ac98e7a15776fa37aff1c486cba4a299d510e0d597d88a3e3df862279e",
"ae-110k-test.jsonl":"2172561fc99390619b5b7455c3d1aa866dd648a2c01eab4ae53ae0c054e8eb2a",
"ae-110k-train.jsonl":"17b3cf2e9bd31a21426b8889a55b5c76173c14a92480f970566d657ca53cce95"}
PIN="3f96461b28bd3f0c8ac7c479d595969a9b77d0ab"
# A brand identity is not just its surface token; connected families use owner,
# normalized brand, UPC and description. No one family crosses splits.
def identity(s):return " ".join(re.findall(r"[^\W_]+",m25.fold(s)))
def usda(root):
    raw=[];audit=C.Counter()
    for term,h in USDA.items():
        b=(root/(term+".json")).read_bytes();assert m25.sha(b)==h
        rows=json.loads(b)["foods"];assert len(rows)==100
        for x in rows:
            audit["source_rows"]+=1
            brand=str(x.get("brandName") or "").strip()
            owner=str(x.get("brandOwner") or "").strip();desc=str(x.get("description") or "").strip()
            upc=str(x.get("gtinUpc") or "").strip()
            if not brand or not owner or not desc or not upc: audit["missing_identity"]+=1;continue
            if not (identity(brand) and identity(desc) and identity(owner)):audit["empty_identity"]+=1;continue
            if (" "+identity(brand)+" ") in (" "+identity(desc)+" "):audit["brand_already_in_description"]+=1;continue
            if len(brand)>75 or len(desc)>160 or not re.search(r"[^\W\d_]",brand):audit["long_or_nonword"]+=1;continue
            raw.append((brand,owner,desc,upc))
    parent=list(range(len(raw)));seen={}
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,(brand,owner,desc,upc) in enumerate(raw):
        for typ,value in (("brand",identity(brand)),("owner",identity(owner)),("description",identity(desc)),("upc",upc)):
            key=(typ,value)
            if key in seen:parent[find(i)]=find(seen[key])
            else:seen[key]=i
    groups=C.defaultdict(list)
    for i,r in enumerate(raw):groups[find(i)].append(r)
    # Group hash independent of input ordering. Dedup exact brand/desc within group.
    items=[]
    for rs in groups.values():
        key=m25.dg(sorted({(identity(b),identity(o),identity(d),u) for b,o,d,u in rs}))
        dedup={}
        for b,o,d,u in sorted(rs):dedup.setdefault((identity(b),identity(d)),(b,o,d,u))
        items.append((key,list(dedup.values())))
    items.sort(key=lambda x:m25.dg(["m27-split",x[0]]))
    n=len(items);sp={"train":items[:int(.65*n)],"cal":items[int(.65*n):int(.82*n)],"test":items[int(.82*n):]}
    # Verify family partition across all original stable IDs.
    def keys(gs):return {(k,v) for _,rows in gs for b,o,d,u in rows for k,v in (("brand",identity(b)),("owner",identity(o)),("desc",identity(d)),("upc",u))}
    assert not keys(sp["train"])&keys(sp["cal"]) and not keys(sp["train"])&keys(sp["test"]) and not keys(sp["cal"])&keys(sp["test"])
    audit["eligible_raw"]=len(raw);audit["families"]=n;audit["dedup_rows"]=sum(len(r) for _,r in items);audit["max_family_rows"]=max(map(lambda x:len(x[1]),items))
    return sp,dict(audit)
# Template IDs are disjoint by split (semantic role constructions overlap).
TEMPLATES={
"train":("{b} {p} {w} {q} pcs","{p} by {b}; {q} x {w}","{b} - {p} - {q} pack - {w}",
"brand: {b}; {p} ; {w}","{p} ({b}) {w} x {q}","{b} {p} code {d}","{p} {w} {q} units","{p} brand: {b}; model {d}"),
"cal":("{b} {p}, {w}, {q}-pack","{p} / {b} / {q} x {w}","{p}, brand: {b}; qty {q}","{p} {w} ; {d}"),
"test":("{b}: {p} ({q} ct), {w}","{p} - made by {b} - {w}","{q} pack {b} {p} {w}","{p} / brand: {b} / {q} pcs","{p} {w} code {d}","{p} {q} x {w}")}
ATOK=re.compile(r"[^\W_]+(?:[.'’&+\-][^\W_]+)*|&",re.UNICODE)
def tok(s):return [m.group() for m in ATOK.finditer(m25.fold(s))]
def gen(groups,split):
    rng=random.Random({"train":271,"cal":272,"test":273}[split]);out=[]
    for fam,rows in groups:
        for b,o,p,u in rows:
            # Preserve punctuation and spelling but deliberately vary casing.
            for ti,t in enumerate(TEMPLATES[split]):
                bb=[b.title(),b,b.lower(),b.upper()][(ti+rng.randrange(4))%4]
                pp=[p.title(),p,p.lower(),p.upper()][(ti+rng.randrange(4))%4]
                w=str(rng.choice((25,50,100,125,250,500,750,1000)))+rng.choice((" g","g"," ml","oz"))
                q=str(rng.randrange(2,25));d=str(rng.randrange(100,900))
                raw=t.format(b=bb,p=pp,w=w,q=q,d=d)
                g={"Brand":{m26.normbrand(bb)} if "{b}" in t else set(),"Weight":m26.set_wdc("Weight",[w]) if "{w}" in t else set(),
                   "Number of units":{m25.decimal(q)} if "{q}" in t else set()}
                out.append((fam,raw,g))
    return out
def brand_candidates(raw):
    # Widen candidate reach to digits, ampersands, internal punctuation, up to
    # six contiguous whitespace-delimited tokens. Still exact source spans.
    base=m26.extract(raw)["Brand"];t=m25.Text(raw);s=t.s
    ws=list(ATOK.finditer(s));seen={(c.a,c.b) for c in base};out=list(base)
    for i,a in enumerate(ws):
        for j in range(i,min(i+6,len(ws))):
            b=ws[j]
            if j>i and not s[ws[j-1].end():b.start()].isspace():break
            x,y=t.anchor(a.start(),b.end())
            if (x,y) in seen:continue
            seen.add((x,y));out.append(m26.Cand("Brand",m26.normbrand(raw[x:y]),x,y,raw[x:y]))
    return out
def lexicon(groups):
    br=C.Counter();p=C.Counter()
    for _,rows in groups:
        for b,o,d,u in rows:br.update(set(tok(b)));p.update(set(tok(d)))
    return br,p
def features(raw,c,lex=None):
    x=m26.layout(raw,c);words=tok(c.raw);left=tok(raw[:c.a]);right=tok(raw[c.b:])
    x.update({"candidate_tokens":len(words),"digits":sum(z.isdigit() for z in c.raw),"punct":sum(not z.isalnum() and not z.isspace() for z in c.raw),
              "first_cap":bool(c.raw and c.raw[0].isupper()),"last_cap":bool(c.raw and c.raw[-1].isupper()),
              "prev_cap":bool(raw[:c.a].strip() and raw[:c.a].strip()[-1].isupper()),
              "next_cap":bool(raw[c.b:].strip() and raw[c.b:].strip()[0].isupper())})
    if lex:
        b,p=lex
        def score(w):return math.log((b[w]+.25)/(p[w]+.25))
        x.update({"prior_mean":sum(map(score,words))/max(1,len(words)),
                  "prior_min":min(map(score,words),default=0.),"prior_max":max(map(score,words),default=0.),
                  "prior_first":score(words[0]) if words else 0.,"prior_last":score(words[-1]) if words else 0.,
                  "prev_prior":score(left[-1]) if left else 0.,"next_prior":score(right[0]) if right else 0.,
                  "brand_seen_frac":sum(b[w]>0 for w in words)/max(1,len(words)),
                  "product_seen_frac":sum(p[w]>0 for w in words)/max(1,len(words))})
    return x
def fit_brand(rows,lex):
    X=[];y=[];weights=[]
    for _,raw,g in rows:
        cs=brand_candidates(raw)
        for c in cs:
            X.append(features(raw,c,lex));y.append(int(c.value in g["Brand"]));weights.append(1/max(1,len(cs)))
        X.append({"null":True});y.append(int(not g["Brand"]));weights.append(1.)
    vec=DictVectorizer(sparse=False);a=vec.fit_transform(X);clf=LogisticRegression(C=6,max_iter=1000,class_weight="balanced",random_state=270).fit(a,y,sample_weight=weights)
    return vec,clf,lex
def choose_brand(raw,m,cs=None):
    vec,clf,lex=m;cs=brand_candidates(raw) if cs is None else cs
    cs=cs+[None];X=[features(raw,c,lex) if c else {"null":True} for c in cs]
    p=clf.predict_proba(vec.transform(X))[:,1];i=int(np.argmax(p));return cs[i],float(p[i])
def load_external(root,name,train_brands):
    def read(split):
        n=name+"-"+split+".jsonl";b=(root/n).read_bytes();assert m25.sha(b)==EXT[n];return [json.loads(l) for l in b.splitlines()]
    tr,te=read("train"),read("test")
    seen={m26.normbrand(x["input"]) for x in tr};sm={m25.masked(x["input"]) for x in tr}
    key="Brand" if name=="oa-mine" else "Brand Name"; groups=C.defaultdict(list);audit=C.Counter()
    for x in te:
        a=x["target_scores"].get(key)
        if a is None:audit["missing_label"]+=1;continue
        raw=x["input"];n=m26.normbrand(raw)
        if n in seen or m25.masked(raw) in sm:audit["train_title_overlap"]+=1;continue
        gold={m26.normbrand(k) for k,v in a.items() if k!="n/a" and v==1}
        if gold and not any(g in m26.normbrand(raw) for g in gold):audit["no_literal_brand"]+=1;continue
        groups[n].append((raw,gold,x["category"]))
    rows=[];strict=[]
    for n,xs in sorted(groups.items()):
        raw,g,cat=xs[0]
        if any(y[1]!=g for y in xs):audit["conflicting_duplicate"]+=len(xs);continue
        audit["duplicate_rows"]+=len(xs)-1
        family=next(iter(sorted(g)),m25.masked(raw))
        r=(family,raw,{"Brand":g});rows.append(r)
        if not ({identity(z) for z in g}&train_brands):strict.append(r)
        else:audit["USDA_fit_brand_overlap"]+=1
    audit["retained"]=len(rows);audit["strict"]=len(strict)
    return rows,strict,dict(audit)
def brand_summary(rows,m26models,new_shape,new_lex,thresholds=()):
    results={k:C.Counter() for k in ("first_word","role","M26","M27_shape","M27_lex","M26_oracle","M27_oracle")}
    cal={str(t):C.defaultdict(C.Counter) for t in thresholds};group=C.defaultdict(C.Counter)
    for family,raw,g in rows:
        gold=g["Brand"];base=m26.baseline(raw,"naive")["Brand"];role=m26.baseline(raw,"role")["Brand"]
        o,cs=m26.pred(raw,m26models);old=o["Brand"][0];newcs=brand_candidates(raw);s,ps=choose_brand(raw,new_shape,newcs);l,pl=choose_brand(raw,new_lex,newcs)
        vals={"first_word":base,"role":role,"M26":old.value if old else None,
              "M27_shape":s.value if s else None,"M27_lex":l.value if l else None,
              "M26_oracle":next((c.value for c in cs["Brand"] if c.value in gold),None),"M27_oracle":next((c.value for c in newcs if c.value in gold),None)}
        for k,v in vals.items():
            good=(v in gold) if v is not None else not gold
            z=results[k];z["n"]+=1;z["positive"]+=bool(gold);z["pred"]+=v is not None;z["tp"]+=bool(good and v is not None);z["exact"]+=good;z["wrong"]+=bool(not good and v is not None)
            group[family][k+"_exact"]+=good;group[family]["n"]+=int(k=="M27_lex")
        for threshold in thresholds:
            if l and pl>=threshold:
                z=cal[str(threshold)][family];z["accepted"]+=1;z["wrong"]+=l.value not in gold
    def stats(z):
        return {**dict(z),"f1":2*z["tp"]/max(1,z["pred"]+z["positive"]),"precision":z["tp"]/max(1,z["pred"]),"recall":z["tp"]/max(1,z["positive"])}
    gates={}
    for t,fs in cal.items():
        n=len(fs);w=sum(z["wrong"]>0 for z in fs.values());gates[t]={"accepted":sum(z["accepted"] for z in fs.values()),"wrong":sum(z["wrong"] for z in fs.values()),"families":n,"wrong_families":w,"zero_error_upper":1-.05**(1/n) if n and not w else None}
    fams=sorted(group);arr=np.array([[group[g]["M27_lex_exact"]-group[g]["M26_exact"],group[g]["M27_lex_exact"]-group[g]["M27_shape_exact"],group[g]["n"]] for g in fams])
    if len(arr):
        ix=np.random.default_rng(27).integers(0,len(arr),(1000,len(arr)));den=arr[ix,2].sum(1)
        boot={}
        for j,k in enumerate(("new_vs_M26","lex_vs_shape")):
            v=arr[ix,j].sum(1)/den;boot[k]={"delta":float(arr[:,j].sum()/arr[:,2].sum()),"lo":float(np.quantile(v,.025)),"hi":float(np.quantile(v,.975))}
    else:boot={}
    return {"rows":len(rows),"families":len(fams),"results":{k:stats(z) for k,z in results.items()},"gates":gates,"descriptive_bootstrap_exact":boot}
def run(uroot,extroot,wroot,croot):
    sp,audit=usda(uroot);train,cal,test=(gen(sp[k],k) for k in ("train","cal","test"))
    # Model comparison changes candidate generation and structural fit; lex
    # ablation uses identical fit rows and candidates, vocabulary train only.
    old=m26.fit(m26.gen("train"));shape=fit_brand(train,None);l=fit_brand(train,lexicon(sp["train"]))
    fitbrands={identity(b) for _,rows in sp["train"] for b,_,_,_ in rows}
    gates=(.5,.75,.85,.9,.95,.98,.99,1.01)
    out={"catalog_audit":audit,"catalog_hashes":USDA,"ext_hashes":EXT,"ext_pin":PIN,
         "families":{k:len(v) for k,v in sp.items()},"rows":{k:len(v) for k,v in zip(("train","cal","test"),(train,cal,test))},
         "seal":m25.dg({k:[(f,m25.sha(s.encode())) for f,s,_ in z] for k,z in zip(("train","cal","test"),(train,cal,test))}),
         "numeric_coeff_bytes":l[1].coef_.nbytes+l[1].intercept_.nbytes}
    out["calibration"]=brand_summary(cal,old,shape,l,gates);cg=out["calibration"]["gates"];cut=next((float(t) for t,g in cg.items() if g["zero_error_upper"] is not None and g["zero_error_upper"]<=.05),1.01)
    out["threshold"]=cut;out["synthetic_test"]=brand_summary(test,old,shape,l,(cut,))
    for name in ("oa-mine","ae-110k"):
        a,b,au=load_external(extroot,name,fitbrands)
        out[name]={"audit":au,"all":brand_summary(a,old,shape,l,(cut,)),"unseen_USDA_fit_brand":brand_summary(b,old,shape,l,(cut,))}
    w,wa=m26.wdc(wroot);w=[x for x in w if "Brand" in x[2]]
    c,_,ca=m26.coru(croot)
    out["prior_WDC"]=brand_summary(w,old,shape,l,(cut,));out["prior_CORU"]=brand_summary(c,old,shape,l,(cut,))
    return out
if __name__=="__main__":print(json.dumps(run(*map(Path,sys.argv[1:5])),sort_keys=True,indent=2))
