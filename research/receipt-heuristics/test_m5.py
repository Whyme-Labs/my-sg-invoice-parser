from m5 import *
n=0
def ck(x):
 global n
 assert x;n+=1
def word(t,x,z,y=10):return dict(text=t,x1=x,x2=z,y1=y,y2=y+10)
for t,v in [('USD 12.50',1250),('12.50 EUR',1250),('₹1,23,456.78',12345678),('Rs.12.50',1250),('(12.50)',-1250),('12,500',1250000),('0.00',0)]:
 ck(money(t)==v)
for t in ('1234 567','123/45','5%','12:30','1,2,3','USD','foo123','8.5555'):
 ck(money(t) is None)
ck(region_value(['TOTAL',':','USD','12.50'])==1250)
ck(region_value(['tax','5','%','12.50'])==1250)
ck(region_value(['TOTAL','12.50','15.00']) is None)
g,tag=gold(dict(ner_tags=[1,1,1,13,13,13,13,13],bboxes=[[1,1,2,2]]*3+[[3,3,4,4]]*2+[[5,5,6,6]]*3,tokens=['TOTAL','12.50','USD','SUBTOTAL','10.00','tax','2.50','USD']))
ck(tag==1 and g==dict(total_price=1250,subtotal_price=1000,tax_price=250))
a=extended_candidates([word('Rs.12.50',50,95),word('Total',0,30)],(200,100));ck(any(c['value']==1250 and len(parts)==1 for c,ctx,parts in a))
a=extended_candidates([word('12.',50,70),word('50',72,85)],(200,100));ck(any(c['value']==1250 and len(parts)==2 for c,ctx,parts in a))
ck(not any(c['value']==1234500 for c,ctx,parts in extended_candidates([word('12',10,20),word('345',22,40)],(200,100))))
ck(not any(c['value']==1250 for c,ctx,parts in extended_candidates([word('12.',10,30),word('50',100,120)],(200,100))))
ck(crop_boxes([word('TOTAL',0,30),word('12.50',100,130)],(200,100))==[(0,5,200,26)])
ck(not crop_boxes([word('total',0,30),word('words',40,80)],(200,100)))
def v(score,calls=1):
 f={k:dict(score) for k in F};return dict(raw=f,extended=f,hand={k:1000 for k in F},calls=calls,failed=0,seconds=float(calls))
r=dict(target=dict(total_price=1200,subtotal_price=None,tax_price=None),views=dict(primary=v({'1000':.8,'1200':.77}),sparse=v({'1200':.75}),upscale=v({'1200':.9}),crop=v({},0)))
p,names=predict(r,('single',0.,0.,False));ck(p['total_price']['best'][0]==1000 and names==['primary'])
p2,ns=predict(r,('sparse',0.,.1,True));ck(p2['total_price']['best'][0]==1200 and ns==['primary','sparse'])
for f in F:ck(str(p2[f]['best'][0]) in p2[f]['reachable'])
for g in ({k:None for k in F},{k:9999 for k in F}):
 ck(predict(dict(r,target=g),('adaptive_sparse',.1,.1,True))==predict(r,('adaptive_sparse',.1,.1,True)))
ck(predict(r,('adaptive_sparse',.01,.1,True))[1]==['primary'])
ck(predict(r,('adaptive_sparse',.1,.1,True))[1]==['primary','sparse'])
m=metric([r],[(p2,ns)],{f:0. for f in F})
ck(m['fields']['total_price']['correct']==1 and m['fields']['tax_price']['unlabeled_output']==1)
ck(m['calls']==2 and m['record_exact']==0 and m['present_record_exact']==1)
print(n,'M5 assertions passed')
