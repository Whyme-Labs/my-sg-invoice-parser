from m3 import *
def w(text,x1,x2,y=10):return dict(text=text,x1=x1,x2=x2,y1=y,y2=y+10)
def vals(words,size=(200,100)):
    return {(r['kind'],r['candidate']['value']) for r in repairs(words,size)}
checks=0
def check(x):
    global checks
    assert x
    checks+=1
check(('join',1234) in vals([w('Total',0,30),w('12.',100,118),w('34',121,133)]))
check(('join',1234) in vals([w('Total',0,30),w('12',100,112),w('.',114,116),w('34',118,130)]))
check(('join',1234) not in vals([w('12.',10,20),w('34',100,112)]))
check(('join',1234) not in vals([w('12',10,20),w('34',22,34)]))
check(('join',1234) not in vals([w('12.',10,20),w('34',22,34,45)]))
check(('substitute',1050) in vals([w('1O.50',20,42)]))
check(('substitute',1000) not in vals([w('lO.OO',20,42)]))
check(('substitute',1500) not in vals([w('IS00',20,42)]))
check(bbox([w('Subtotal',0,30),w('Total',0,30,40)],(200,100))[1]>=30)
check(bbox([w('Total',0,30),w('Qty',40,60)],(200,100)) is None)
check(bbox([w('Tax',0,30)],(200,100)) is None)
# Provenance and coverage: same raw candidate recognized by another source can gain
# consensus; alternative repairs of same number cannot independently count.
r=dict(raw={'1000':.8,'1200':.75},join={'1200':.85},substitute={'1200':.88},whole={'1200':.79},crop={'1200':.79},region=True,target='1200',
       t0=1.,tr=.01,tw=.5,tc=.2,fail=False,crop_fail=False,whole_fail=False)
p=('both','none',None,.1,.1,0)
check(decide(r,*p)[0]=='1000')
p=('both','label',None,.1,.1,0)
check(decide(r,*p)[0]=='1200')
check(acquire(r,'label',.75)==None)
check(acquire(r,'label',None)=='crop')
check(acquire(dict(r,region=False),'label',None)=='whole')
check(evaluate([r],p)['correct']==1)
check(evaluate([r],p)['calls']==2)
for target in ('None','1000','1200','999999'):
    check(decide(dict(r,target=target),*p)==decide(r,*p))
# Focal union preserves primary candidates even if extra view fails.
check(decide(dict(r,crop={}),*p)[1]>=set(r['raw']))
check(len(repairs([w('1O.50',i*30,i*30+20) for i in range(50)],(2000,100)))<=32)
print(checks,'assertions passed')
