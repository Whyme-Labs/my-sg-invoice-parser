"""Authored controlled operand-binding checks; never reported as real-corpus performance."""
import itertools,json
from m25 import *
AR_TRANS=str.maketrans("0123456789.","٠١٢٣٤٥٦٧٨٩٫")
def ar(s):return str(s).translate(AR_TRANS)
def canonical_expected(g):
    return {f:canonical(f,g.get(f)) for f in FIELDS}
def main():
    cases=[]
    for style,(w,u),q,p in itertools.product(range(4),[("50","g"),("0.5","kg"),("250","ml"),("1.5","l")],(2,6,12),("1.25","3.50")):
        total=str(Decimal(p)*q)
        if style==0:s=f"brand: Cedar Lab | {q} x {w}{u} box price: {p} total price: {total}";pack="box"
        elif style==1:s=f"ماركة: Cedar Lab | {ar(q)}×{ar(w)}{u} علبة السعر: {ar(p)} الاجمالي: {ar(total)}";pack="box"
        elif style==2:s=f"brand: Cedar Lab | {w}{u} x {q} كيس price: {p} total: {total}";pack="bag"
        else:s=f"brand: Cedar Lab | {q} pcs {w}{u} bottle price: {p} total price: {total}";pack="bottle"
        cases.append((s,{"Brand":"Cedar Lab","Weight":w+u,"Unit":u,"Number of units":str(q),"Pack":pack,"Price":p,"T.Price":total}))
    # Explicit contradictions, missing count, currency ambiguity, no false assignments.
    controls=[
        ("fictional SKU 99123 50g",{"Weight":"50g","Unit":"g"}),
        ("fictional 50g 100g 12pcs 6pcs box bag",{}),
        ("fictional 12pcs 50g total price: 30",{"Weight":"50g","Unit":"g","Number of units":"12","T.Price":"30"}),
        ("fictional 15ج",{}),
        ("fictional 12pcs 50g price: 2 price: 3",{"Weight":"50g","Unit":"g","Number of units":"12"}),
        ("fictional item x12",{}),
        ("fictional 0.5kg 500g",{"Weight":"500g"}),
        ("fictional ٥٠جم ٢٥٠مل",{}),
    ]
    cases+=controls
    results={}
    for mode in MODES:
        rr=C.Counter();errs=C.Counter()
        for s,g in cases:
            out=detect(s,mode);validate_evidence(s,out);expected=canonical_expected(g)
            pred={f:canonical(f,v.value) if v else None for f,v in out.items()}
            rr["all_exact"]+=pred==expected;rr["cases"]+=1
            for f in FIELDS:
                rr["field_exact"]+=pred[f]==expected[f]
                if pred[f]!=expected[f]:errs[f]+=1
                rr["wrong_affirmative"]+=pred[f] is not None and pred[f]!=expected[f]
        results[mode]=dict(rr,field_errors=dict(errs))
    assert results["strict"]["all_exact"]==len(cases),results["strict"]
    return dict(cases=len(cases),authored_compositional=96,authored_controls=len(controls),results=results,note="Designed grammar coverage, not independent naturalistic evidence. Brand hypotheses and dataset defaults are deliberately not considered observed facts.")
if __name__=="__main__":print(json.dumps(main(),sort_keys=True,indent=2))
