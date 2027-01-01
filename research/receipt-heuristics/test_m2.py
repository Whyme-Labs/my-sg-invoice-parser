from m2 import *
def v(vals,top,score,margin,baseline,ratio=3.):
    return dict(vals=vals,top=top,score=score,margin=margin,baseline=baseline,ratio=ratio,failed=False,seconds=1.)
r=dict(target='1200',views={
    'psm6':v({'1000':[.9,1],'1200':[.8,0]},'1000',.9,.1,'1000'),
    'psm11':v({'1200':[.85,1]},'1200',.85,.85,'1200'),
    'contrast4':v({},None,0,0,'None')})
checks=0
def check(x):
    global checks
    assert x
    checks+=1
check(select(r,['psm6'],.1,0)=='1000')
check(select(r,['psm6','psm11'],.1,0)=='1200')
check(select(r,['psm6','psm11'],0,0)=='1000')
check(select(r,['contrast4'],0,0) is None)
p=('margin','psm11',.2,.1,0)
check(acquire(r,p)==['psm6','psm11'])
check(acquire(r,('margin','psm11',.05,.1,0))==['psm6'])
e=evaluate([r],p)
check(e['correct']==1 and e['wrong']==0 and e['calls']==2 and e['reachable']==1)
for target in ('None','83838','1000','1200'):
    q=dict(r,target=target)
    check(acquire(q,p)==acquire(r,p))
    check(select(q,acquire(q,p),p[3],p[4])==select(r,acquire(r,p),p[3],p[4]))
check(evaluate([r],('single','contrast4',0,0,0))['abstain']==1)
check(evaluate([r],('single','psm6',0,0,.95))['abstain']==1)
print(checks,'assertions passed')
