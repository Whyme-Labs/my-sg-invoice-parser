"""Retrospective component diagnostic; fit never sees external source."""
import json,sys
from pathlib import Path
import m26
# Remove lexical-role signals and neighboring measurement cues, retain geometry/case.
layout=m26.layout
drop=("left_brand","right_brand","left_pack","right_pack","left_price","right_price","span_marker","left_mult","right_mult","right_weight","left_close_weight","currency")
def without_context(raw,c):
    return {k:v for k,v in layout(raw,c).items() if k not in drop}
m26.layout=without_context
train=m26.gen("train")
models=m26.fit(train)
wr,_=m26.wdc(Path(sys.argv[1]))
exact,masked,_=m26.coru(Path(sys.argv[2]))
out={}
for key,rows in (("synthetic_test",m26.gen("test")),("wdc",wr),("coru_retrospective",exact),("coru_masked",masked)):
    x=m26.stats(rows,models,1.01)
    out[key]={"rows":len(rows),"families":x["families"],"learned":x["results"]["learned"],"exact_record":x["exact_record"]["learned"]}
print(json.dumps(out,sort_keys=True,indent=2))
