"""Bounded, local multilingual line OCR evaluation. No raw text/image export."""
import collections as C, csv, hashlib, io, json, os, re, statistics as S, subprocess, sys, time, unicodedata, zipfile
from pathlib import Path
from PIL import Image, ImageOps
PIN="b032b74f26346da8c4c090d37079b51adbadcb6d"
SHA="724f93707d135e861c63dbb4743ff11b187820273f3de6b7f7a9050ed4816f2c"
SEED="m24-coru-ocr-balanced-v1"
BEST_PIN="62367fe704461011109aafb29855b0ebb74b6f3d"
MODELS={"fast_en":"7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2","fast_ar":"e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729","best_en":"8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba","best_ar":"ab9d157d8e38ca00e7e39c7d5363a5239e053f5b0dbdb3167dde9d8124335896"}
VARIANTS={"fast_en":("fast","eng"),"fast_ar":("fast","ara"),"fast_en_ar":("fast","eng+ara"),"fast_ar_en":("fast","ara+eng"),"best_en_ar":("best","eng+ara"),"best_ar_en":("best","ara+eng")}
def sha(data):return hashlib.sha256(data).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"))
def dg(x):return sha(canon(x).encode())
def normal(s):return " ".join(unicodedata.normalize("NFC",s).split())
def decode_label(raw):
    obj=json.loads(raw.decode("utf-8-sig"))
    if not isinstance(obj,list) or not all(isinstance(x,str) for x in obj):raise ValueError("Expected JSON string-list label")
    return normal(" ".join(obj))
def script(s):
    ar=any("\u0600"<=x<="\u06ff" and unicodedata.category(x).startswith("L") for x in s)
    en=bool(re.search("[A-Za-z]",s))
    return "mix" if ar and en else "ar" if ar else "en" if en else "other"
def digits(s):
    # Preserve each contiguous sequence and punctuation; normalize Unicode decimal digits only.
    s="".join(str(unicodedata.decimal(x)) if x.isdecimal() else x for x in s)
    return re.findall(r"\d+(?:[.,\u066b\u066c]\d+)*",s.translate(str.maketrans({"\u066b":".","\u066c":","})))
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,p[j]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
def contact(s):
    # Narrow screening, not proof of de-identification. Never export strings.
    return bool(re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?:\+?\d[\s\-()]*){9,}|\b(?:https?://|www\.)",s,re.I))
def stem(k):
    m=re.fullmatch(r"(.*)_(line_\d+|merchant|total|date|no)",k)
    return (m.group(1), "line" if m.group(2).startswith("line_") else m.group(2)) if m else (k,"other")
def inventory(z,rq):
    names={x.filename for x in z.infolist() if not x.is_dir()}
    assert all(not x.startswith("/") and ".." not in x.split("/") for x in names)
    imgs={n[:-4] for n in names if n.endswith(".jpg")};txt={n[:-4] for n in names if n.endswith(".txt")}
    assert imgs==txt and len(imgs)==4523
    rqids={x[0] for x in rq};rqhash={x[1] for x in rq};out=[];hashes=C.Counter()
    for k in sorted(imgs):
        root,kind=stem(k); name=root.rsplit("/",1)[-1];data=z.read(k+".jpg"); h=sha(data);hashes[h]+=1
        t=decode_label(z.read(k+".txt"))
        # Exact same UUID or hash only; absence does not establish independent receipt families.
        overlap=name in rqids or h in rqhash
        out.append(dict(k=k,root=root,kind=kind,h=h,script=script(t),label_hash=sha(t.encode()),contact=contact(t),overlap=overlap,empty=not t))
    meta=dict(rows=len(out),groups=len({x["root"] for x in out}),kinds=dict(C.Counter(x["kind"] for x in out)),
              scripts=dict(C.Counter(x["script"] for x in out)),duplicates=sum(v>1 for v in hashes.values()),
              duplicate_rows=sum(v for v in hashes.values() if v>1),rq_exact_overlap=sum(x["overlap"] for x in out),
              rq_parent_overlap=len({x["root"] for x in out if x["overlap"]}),contact_rows=sum(x["contact"] for x in out),
              empty=sum(x["empty"] for x in out))
    eligible=[x for x in out if hashes[x["h"]]==1 and not x["contact"] and not x["overlap"] and not x["empty"]]
    meta["eligible"]=len(eligible)
    return eligible,meta
def select(rows):
    chosen=[];roots=set();target=[("line",s,32) for s in ("en","ar","mix","other")]+[("total",None,24)]
    for kind,s,n in target:
        cand=sorted((x for x in rows if x["kind"]==kind and (s is None or x["script"]==s)),key=lambda x:dg([SEED,x["k"]]))
        ct=0
        for x in cand:
            if x["root"] in roots:continue
            roots.add(x["root"]);chosen.append(x);ct+=1
            if ct==n:break
        assert ct==n,(kind,s,ct)
    return chosen
def ocr(image,folder,lang):
    buf=io.BytesIO();image.save(buf,format="PNG");start=time.perf_counter()
    try:
        p=subprocess.run(["tesseract","stdin","stdout","--tessdata-dir",str(folder),"-l",lang,"--psm","7","-c","tessedit_create_tsv=1"],
                         input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=25,check=True,
                         env=dict(os.environ,OMP_THREAD_LIMIT="1"))
        w=[x for x in csv.DictReader(p.stdout.decode("utf-8","strict").splitlines(),delimiter="\t") if x["level"]=="5" and x["text"].strip()]
        # Tesseract TSV word order retained, bidi order not silently rearranged.
        text=normal(" ".join(x["text"] for x in w));conf=[float(x["conf"]) for x in w]
        return text, float(S.mean(conf)) if conf else -1,False,round(time.perf_counter()-start,4)
    except (UnicodeError,ValueError,KeyError,subprocess.SubprocessError):
        return "",-1,True,round(time.perf_counter()-start,4)
def score(g,p):
    a=normal(g);b=normal(p);n=digits(a);m=digits(b)
    return dict(chars=len(a),ced=ed(a,b),words=len(a.split()),wed=ed(a.split(),b.split()),
                exact=int(a==b),has_num=int(bool(n)),num_exact=int(bool(n) and n==m),empty=int(not b))
def pick(a,b):return b if b["confidence"]>a["confidence"] else a
def collect(z,chosen,fast,best,cache):
    done={x["key"]:x for x in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
    for x in chosen:
        key=sha(x["k"].encode())
        if key in done:continue
        t=decode_label(z.read(x["k"]+".txt"))
        assert sha(t.encode())==x["label_hash"]
        im=Image.open(io.BytesIO(z.read(x["k"]+".jpg"))).convert("RGB")
        obs={}
        for name,(f,lang) in VARIANTS.items():
            pred,conf,failed,secs=ocr(im,fast if f=="fast" else best,lang)
            obs[name]=dict(score(t,pred),confidence=conf,failed=failed,seconds=secs,output_contact=contact(pred))
        # Policy fixed prior to scoring. Low-resolution reread is based on image height only.
        if im.height<32:
            scale=min(4,max(2,round(40/max(1,im.height))))
            up=ImageOps.expand(im.convert("L").resize((im.width*scale,im.height*scale),Image.Resampling.LANCZOS),border=6,fill=255)
            pred,conf,failed,secs=ocr(up,fast,"eng+ara")
            obs["fast_up"]=dict(score(t,pred),confidence=conf,failed=failed,seconds=secs,output_contact=contact(pred))
        record=dict(key=key,script=x["script"],kind=x["kind"],height=im.height,obs=obs)
        with cache.open("a") as f:f.write(canon(record)+"\n")
        done[key]=record
        if len(done)%16==0:print("completed",len(done),file=sys.stderr,flush=True)
    assert set(done)=={sha(x["k"].encode()) for x in chosen}
    return [done[sha(x["k"].encode())] for x in chosen]
def summarize(records):
    selections={}
    for r in records:
        o=r["obs"]
        # Actual fully blind selectors; retain all measured variants for matched comparison.
        a=o["fast_en_ar"];b=o["fast_ar_en"]
        s=pick(a,b)
        # Both language orders are run, no oracle script-based selection.
        o["fast_dual_conf"]=dict(s,seconds=a["seconds"]+b["seconds"],failed=a["failed"] or b["failed"],
                                  output_contact=a["output_contact"] or b["output_contact"])
        a=o["best_en_ar"];b=o["best_ar_en"];s=pick(a,b)
        o["best_dual_conf"]=dict(s,seconds=a["seconds"]+b["seconds"],failed=a["failed"] or b["failed"],
                                  output_contact=a["output_contact"] or b["output_contact"])
        a=o["fast_en_ar"];b=o.get("fast_up")
        o["fast_height_conf"]=dict(a) if b is None else dict(pick(a,b),seconds=a["seconds"]+b["seconds"],failed=a["failed"] or b["failed"],output_contact=a["output_contact"] or b["output_contact"])
    # Exclude a row from all variants if ANY emits a narrow contact pattern, to preserve pairing.
    # Count excluded separately. This is a conservative diagnostic, not an independent privacy audit.
    retained=[r for r in records if not any(x["output_contact"] for x in r["obs"].values())]
    modes=list(VARIANTS)+["fast_dual_conf","best_dual_conf","fast_height_conf"]
    def agg(sub):
        ret={}
        for name in modes:
            xs=[r["obs"][name] for r in sub];s=C.Counter()
            for x in xs:
                for k in ("chars","ced","words","wed","exact","has_num","num_exact","empty","failed"):s[k]+=x[k]
            ret[name]=dict(s,n=len(xs),cer=round(s["ced"]/max(1,s["chars"]),6),wer=round(s["wed"]/max(1,s["words"]),6),
                           mean_seconds=round(S.mean(x["seconds"] for x in xs),4) if xs else 0)
        return ret
    line=[r for r in retained if r["kind"]=="line"]
    groups={s:agg([r for r in line if r["script"]==s]) for s in ("en","ar","mix","other")}
    paired={}
    for mode in modes[1:]:
        a=[(r["obs"]["fast_en_ar"],r["obs"][mode]) for r in line]
        paired[mode]={"exact_rescues":sum(not x["exact"] and y["exact"] for x,y in a),"exact_regressions":sum(x["exact"] and not y["exact"] for x,y in a),
                      "numeric_rescues":sum(x["has_num"] and not x["num_exact"] and y["num_exact"] for x,y in a),
                      "numeric_regressions":sum(x["has_num"] and x["num_exact"] and not y["num_exact"] for x,y in a)}
    return dict(selected=len(records),retained=len(retained),output_contact_excluded=len(records)-len(retained),
                actual_ocr_calls=sum(len(VARIANTS)+("fast_up" in r["obs"]) for r in records),
                actual_failures=sum(x["failed"] for r in records for k,x in r["obs"].items() if k in VARIANTS or k=="fast_up"),
                height_rereads=sum("fast_up" in r["obs"] for r in records),lines=agg(line),by_script=groups,
                labelled_total_crops=agg([r for r in retained if r["kind"]=="total"]),paired=paired)
def main(root,fast,best,rqfp,run):
    assert sha((root/"test.zip").read_bytes())==SHA
    for folder,kind in ((fast,"fast"),(best,"best")):
        for lang,n in (("eng","en"),("ara","ar")):assert sha((folder/(lang+".traineddata")).read_bytes())==MODELS[kind+"_"+n]
    with zipfile.ZipFile(root/"test.zip") as z:
        rows,meta=inventory(z,json.loads(rqfp.read_text()));chosen=select(rows)
        seal=dict(pin=PIN,sha=SHA,seed=SEED,selection=dg([[x["k"],x["label_hash"],x["h"]] for x in chosen]),
                  selected=len(chosen),inventory=meta,model_hashes=MODELS,best_pin=BEST_PIN,
                  selected_groups=dict(C.Counter(x["kind"]+"_"+x["script"] for x in chosen)))
        path=root/"seal.json"
        if path.exists():assert json.loads(path.read_text())==seal
        else:path.write_text(canon(seal))
        if not run:return seal
        rec=collect(z,chosen,fast,best,root/"scores.jsonl")
        return dict(seal=seal,evaluation=summarize(rec))
if __name__=="__main__":
    root,fast,best,rqfp=map(Path,sys.argv[1:5]);print(json.dumps(main(root,fast,best,rqfp,len(sys.argv)>5),indent=2,sort_keys=True))
