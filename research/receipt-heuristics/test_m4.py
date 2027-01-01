from m4 import *
count=0
def check(ok):
    global count
    assert ok
    count+=1
def make_view(f,seconds=1.,failed=False,base=None):
    return dict(fields={x:dict(f.get(x,{})) for x in FIELDS},
      baseline={x:(base or {}).get(x) for x in FIELDS},seconds=seconds,failed=failed)
def r():
    p=make_view({'total_price':{'1100':.78,'1000':.80},'subtotal_price':{'1000':.8},'tax_price':{'100':.9},'cashprice':{'2000':.9},'changeprice':{'900':.9}},base={'total_price':1000})
    a=make_view({'total_price':{'1100':.75},'subtotal_price':{'1000':.75}},.5)
    return {'target':dict(zip(FIELDS,[1100,1000,100,2000,900])),'views':{'psm6':p,'contrast4':a,'reference':p}}
row=r();p,raw,vv=predict(row,'single',0.,0.,0.)
check(p['total_price'][0]==1000);check(vv==('psm6',))
q,qr,qv=predict(row,'single',0.,0.,.2)
check(q['total_price'][0]==1100)
check(set(qr['total_price'])=={'1000','1100'})
for f in FIELDS:
    check(q[f][0] is None or str(q[f][0]) in qr[f])
p2,raw2,vv2=predict(row,'always',0.,.1,0.)
check(p2['total_price'][0]==1100);check(vv2==('psm6','contrast4'))
check(view_choice(row,'conf',.75)==('psm6',));check(view_choice(row,'conf',.85)==('psm6','contrast4'))
check(view_choice(row,'margin',.05)==('psm6','contrast4'))
check(view_choice(row,'margin',.001)==('psm6',))
for target in ({f:None for f in FIELDS},{f:999999 for f in FIELDS},dict(row['target'])):
    for policy in [('single',0.,0.,.2),('always',0.,.1,.2),('conf',.85,.1,0.),('handwritten',0.,0.,0.)]:
        check(predict(dict(row,target=target),*policy)==predict(row,*policy))
# Missing third printed amount cannot be invented even with exact subtraction.
row2=r();row2['views']['psm6']['fields']['tax_price']={}
p3,raw3,_=predict(row2,'single',0.,0.,.2)
check(p3['tax_price']==(None,0.));check(not raw3['tax_price'])
# A failed second view never destroys first-view coverage.
row3=r();row3['views']['contrast4']=make_view({},.5,True)
a,ra,va=predict(row3,'always',0.,.1,.2)
check(ra==raw);check(va==('psm6','contrast4'))
check(evaluate([row3],[(a,ra,va)],{f:0 for f in FIELDS})['failed_calls']==1)
# Unknown gold values are not automatically true negatives or proven errors.
row4=r();row4['target']['tax_price']=None
m=evaluate([row4],[(q,qr,qv)],{f:0 for f in FIELDS})
check(m['fields']['tax_price']['output_without_label']==1)
check(m['fields']['tax_price']['wrong_present']==0)
check(m['record_exact']==0)
check(m['present_fields_exact']==1)
check(m['correct_fields']==4)
check(evaluate([row],[(q,qr,qv)],{f:0 for f in FIELDS})['record_exact']==1)
# Score floor suppresses weak candidates, independent of label.
check(threshold((123,.6),.7) is None);check(threshold((123,.7),.7)==123)
# Timing counts only selected views, not reference or oracle counterfactuals.
check(evaluate([row],[(p2,raw2,vv2)],{f:0 for f in FIELDS})['mean_seconds']==1.5)
check(evaluate([row],[(p2,raw2,vv2)],{f:0 for f in FIELDS})['calls']==2)
print(count,'M4 assertions passed')
