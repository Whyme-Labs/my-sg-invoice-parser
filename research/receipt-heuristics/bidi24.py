"""Retrospective format/order diagnostic on already exposed Arabic and mixed crops."""
import collections as C, io, json, os, subprocess, sys, time, unicodedata, zipfile
from pathlib import Path
from m24 import *
def plain(im,folder):
    b=io.BytesIO();im.save(b,format="PNG")
    try:
        p=subprocess.run(["tesseract","stdin","stdout","--tessdata-dir",str(folder),"-l","ara+eng","--psm","7"],input=b.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=25,check=True,env=dict(os.environ,OMP_THREAD_LIMIT="1"))
        return p.stdout.decode("utf8"),False
    except (UnicodeError,subprocess.SubprocessError):return "",True
def strip_cf(s):return normal("".join(c for c in s if unicodedata.category(c)!="Cf"))
def bag(g,p):
    return sum((C.Counter(g.split())&C.Counter(p.split())).values())
def main(root,best,rq):
    cache=root/"bidi-scores.jsonl"
    with zipfile.ZipFile(root/"test.zip") as z:
        rows,_=inventory(z,json.loads(rq.read_text()));chosen=select(rows)
        old={x["key"]:x for x in map(json.loads,(root/"scores.jsonl").read_text().splitlines())}
        chosen=[x for x in chosen if x["kind"]=="line" and x["script"] in ("ar","mix") and not any(y["output_contact"] for y in old[sha(x["k"].encode())]["obs"].values())]
        # 12 per stratum, fixed hash sub-selection, retrospective only.
        chosen=[x for s in ("ar","mix") for x in sorted((y for y in chosen if y["script"]==s),key=lambda y:dg(["bidi-format-v1",y["k"]]))[:12]]
        assert len(chosen)==24
        done={x["key"]:x for x in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
        for x in chosen:
            key=sha(x["k"].encode())
            if key in done:continue
            g=decode_label(z.read(x["k"]+".txt"));im=Image.open(io.BytesIO(z.read(x["k"]+".jpg"))).convert("RGB")
            v,_,fail,_=ocr(im,best,"ara+eng");p,pfail=plain(im,best)
            candidates={"tsv":v,"plain":normal(p),"plain_strip_cf":strip_cf(p),"tsv_reverse_words":" ".join(v.split()[::-1]),
                        "plain_reverse_words":" ".join(strip_cf(p).split()[::-1])}
            r=dict(key=key,script=x["script"],fail=fail or pfail,contact=any(contact(t) for t in candidates.values()),cf_gold=sum(unicodedata.category(c)=="Cf" for c in g),cf_plain=sum(unicodedata.category(c)=="Cf" for c in p),
                   same_plain_tsv=int(normal(p)==v),metrics={n:dict(score(g,t),bag_words=bag(g,t)) for n,t in candidates.items()})
            # Confirm rerun baseline matches saved score counts before comparing format variants.
            assert all(r["metrics"]["tsv"][k]==old[key]["obs"]["best_ar_en"][k] for k in score(g,v))
            with cache.open("a") as f:f.write(canon(r)+"\n")
            done[key]=r
    assert set(done)=={sha(x["k"].encode()) for x in chosen}
    retained=[r for r in done.values() if not r["contact"]]
    metrics={}
    for name in ("tsv","plain","plain_strip_cf","tsv_reverse_words","plain_reverse_words"):
        s=C.Counter()
        for r in retained:s.update(r["metrics"][name])
        metrics[name]=dict(s,cer=round(s["ced"]/max(1,s["chars"]),6),wer=round(s["wed"]/max(1,s["words"]),6),bag_word_recall=round(s["bag_words"]/max(1,s["words"]),6))
    return dict(selected=len(done),retained=len(retained),failed=sum(r["fail"] for r in done.values()),selection=dg(sorted(done)),cf_gold=sum(r["cf_gold"] for r in retained),cf_plain=sum(r["cf_plain"] for r in retained),same_plain_tsv=sum(r["same_plain_tsv"] for r in retained),metrics=metrics,note="Retrospective protocol sensitivity only, not an optimized output selector or independent cohort.")
if __name__=="__main__":print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
