from copy import deepcopy
from sroie import ref_tokens,need_recheck,metrics
from receipt import candidates,features,amount
words=ref_tokens(['TOTAL RM 12.60','TAX 0.60'],[[10,20,180,32],[10,40,180,52]],(200,80))
assert [w['text'] for w in words]==['TOTAL','RM','12.60','TAX','0.60']
assert all(w['x2']>w['x1'] and w['y2']>w['y1'] for w in words)
cs=candidates(words,(200,80))
assert {c['value'] for c in cs}=={1260,60}
f=[features(c,cs,True) for c in cs]
r=dict(cs=cs,target={'total_price':1260});p=deepcopy(r);p['target']['total_price']=60;p['merchant']='poison';p['future']='poison'
assert f==[features(c,p['cs'],True) for c in p['cs']]
assert metrics([r],[(1260,.9)],.8)['correct']==1
assert metrics([p],[(1260,.9)],.8)['wrong']==1
assert need_recheck((1260,.79),1260)
assert need_recheck((1260,.95),600)
assert not need_recheck((1260,.95),1260)
assert need_recheck((None,0.),None)
print('10 SROIE assertions passed')
