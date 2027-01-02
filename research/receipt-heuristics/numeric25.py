"""Fresh CORU-crop numeric sequence vs multiset diagnostic. No tuning or raw export."""
import collections as C,io,json,sys,unicodedata,zipfile
from pathlib import Path
from PIL import Image
import m24
import bidi24
SEED="m25-fresh-numeric-order-v1"
def excluded_roots(z,fp,root):
    corrected=m24.select(m24.inventory(z,fp)[0])
    def digest(rows):return m24.dg([[x["k"],x["label_hash"],x["h"]] for x in rows])
    assert digest(corrected)==json.loads((root/"seal.json").read_text())["selection"]
    decoder=m24.decode_label
    try:
        m24.decode_label=lambda r:m24.normal(r.decode("utf-8-sig"))
        invalid=m24.select(m24.inventory(z,fp)[0])
        assert digest(invalid)==json.loads((root/"invalid-json-string-seal.json").read_text())["selection"]
    finally:m24.decode_label=decoder
    return {x["root"] for x in corrected+invalid}
def score(g,p):
    out=m24.score(g,p);a=m24.digits(g);b=m24.digits(p)
    assert a
    out.update(num_bag_exact=int(C.Counter(a)==C.Counter(b)),numeric_ref=len(a),numeric_matched=sum((C.Counter(a)&C.Counter(b)).values()),
               numeric_extra=sum((C.Counter(b)-C.Counter(a)).values()),
               words_matched=sum((C.Counter(g.split())&C.Counter(p.split())).values()))
    assert out["num_exact"]<=out["num_bag_exact"]
    return out
def select(z,rows,excluded):
    chosen=[];seen=set(excluded)
    for s in ("ar","mix"):
        candidates=sorted((x for x in rows if x["kind"]=="line" and x["script"]==s),key=lambda x:m24.dg([SEED,x["k"]]))
        count=0
        for x in candidates:
            if x["root"] in seen:continue
            t=m24.decode_label(z.read(x["k"]+".txt"))
            if not m24.digits(t):continue
            seen.add(x["root"]);chosen.append(x);count+=1
            if count==18:break
        assert count==18
    return chosen
def main(root,fast,best,fp,cache):
    assert m24.sha((root/"test.zip").read_bytes())==m24.SHA
    for folder,tag in ((fast,"fast"),(best,"best")):
        for lang,n in (("eng","en"),("ara","ar")):assert m24.sha((folder/(lang+".traineddata")).read_bytes())==m24.MODELS[tag+"_"+n]
    with zipfile.ZipFile(root/"test.zip") as z:
        rq=json.loads(fp.read_text());excluded=excluded_roots(z,rq,root);rows,meta=m24.inventory(z,rq);chosen=select(z,rows,excluded)
        seal=dict(source_pin=m24.PIN,source_sha=m24.SHA,seed=SEED,excluded_exposed_roots=len(excluded),selected=len(chosen),
                  selection=m24.dg([[x["k"],x["label_hash"],x["h"]] for x in chosen]),by_script=dict(C.Counter(x["script"] for x in chosen)))
        p=cache.with_name("numeric-seal.json")
        if p.exists():assert json.loads(p.read_text())==seal
        else:p.write_text(m24.canon(seal))
        done={x["key"]:x for x in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
        for x in chosen:
            k=m24.sha(x["k"].encode())
            if k in done:continue
            g=m24.decode_label(z.read(x["k"]+".txt"));assert m24.sha(g.encode())==x["label_hash"]
            im=Image.open(io.BytesIO(z.read(x["k"]+".jpg"))).convert("RGB")
            a,_,af,at=m24.ocr(im,fast,"eng+ara")
            b,_,bf,bt=m24.ocr(im,best,"ara+eng")
            c,cf=bidi24.plain(im,best);c=bidi24.strip_cf(c)
            r=dict(key=k,script=x["script"],contact=any(m24.contact(v) for v in (a,b,c)),fail=af+bf+cf,
                   scores={n:score(g,t) for n,t in (("fast_tsv",a),("best_tsv",b),("best_plain_strip",c))})
            with cache.open("a") as f:f.write(m24.canon(r)+"\n")
            done[k]=r
        assert set(done)=={m24.sha(x["k"].encode()) for x in chosen}
    retained=[x for x in done.values() if not x["contact"]]
    def agg(rows):
        out={}
        for n in ("fast_tsv","best_tsv","best_plain_strip"):
            c=C.Counter()
            for r in rows:c.update(r["scores"][n])
            out[n]=dict(c,n=len(rows),cer=c["ced"]/max(1,c["chars"]),wer=c["wed"]/max(1,c["words"]),
                        numeric_token_recall=c["numeric_matched"]/max(1,c["numeric_ref"]),bag_word_recall=c["words_matched"]/max(1,c["words"]),
                        order_only_errors=c["num_bag_exact"]-c["num_exact"])
        return out
    return dict(seal=seal,selected=len(done),retained=len(retained),excluded_contact=len(done)-len(retained),calls=len(done)*3,
                failed=sum(x["fail"] for x in done.values()),all=agg(retained),
                by_script={s:agg([x for x in retained if x["script"]==s]) for s in ("ar","mix")},
                note="Fresh filename-root-disjoint crops relative to both M24 seals, not new receipt-family verification. Gold numeric presence used for evaluation stratification only. No output selector trained.")
if __name__=="__main__":print(json.dumps(main(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
