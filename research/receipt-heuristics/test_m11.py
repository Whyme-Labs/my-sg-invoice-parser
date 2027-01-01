import unittest
import m11
class M11Tests(unittest.TestCase):
 def c(self,f,value,x,prob=.8,view='sparse',width=.08):
  obs=dict(field=f,value=value,p=prob,view=view,x0=x,x1=x+width,y0=.30,y1=.33,order=x,num_order=x,length=1,summary=False)
  return dict(field=f,value=value,obs=[obs],feat=[0.]*20,score=prob,rank=prob,loc=(x,x+width),best=obs)
 def test_printed_arithmetic(self):
  nm=self.c('name','tea',.01);q=self.c('qty',200,.40);u=self.c('unit',500,.60);p=self.c('price',1000,.84,.75);bad=self.c('price',1100,.84,.83)
  row=dict(summary=False,fields={'name':[nm],'qty':[q],'unit':[u],'price':[p,bad]})
  a=m11.choose_tuple(row,{},'heuristic',.25,.0);b=m11.choose_tuple(row,{},'heuristic',.25,.16)
  self.assertEqual(a['value']['price'],1100);self.assertEqual(b['value']['price'],1000);self.assertEqual(b['arithmetic'],1)
  self.assertEqual(set(b['evidence']),set(m11.FIELDS))
  row['fields']['price']=[];c=m11.choose_tuple(row,{},'heuristic',.25,.16)
  self.assertIsNone(c['value']['price']);self.assertEqual(c['arithmetic'],0)
 def test_same_token_collision(self):
  q=self.c('qty',200,.4);u=self.c('unit',200,.4,view='contrast')
  self.assertTrue(m11.conflicts(q,u))
  self.assertFalse(m11.conflicts(q,self.c('unit',200,.7)))
 def test_view_row_alignment(self):
  rows=[dict(view='block',y=.2,h=.02,c=[],summary=False),dict(view='sparse',y=.202,h=.021,c=[],summary=False),dict(view='block',y=.205,h=.02,c=[],summary=False),dict(view='contrast',y=.8,h=.02,c=[],summary=False)]
  g=m11.cluster(rows)
  self.assertEqual(sorted(len(x) for x in g),[1,1,2])
  self.assertTrue(all(len({r['view'] for r in x})==len(x) for x in g))
 def test_summary_and_evidence(self):
  row=dict(summary=True,fields={f:[] for f in m11.FIELDS});self.assertIsNone(m11.choose_tuple(row,{},'heuristic',.25,.1))
  r=dict(summary=False,fields=dict(name=[self.c('name','tea',.1)],qty=[],unit=[],price=[]))
  self.assertIsNone(m11.choose_tuple(r,{},'heuristic',.25,.1))
 def test_gold_matching_one_to_one(self):
  a=dict(fields={'name':[self.c('name','tea',.05)],'qty':[self.c('qty',200,.5)],'unit':[],'price':[self.c('price',1000,.8)]})
  g=[dict(name='tea',qty=200,unit=None,price=1000)]
  self.assertEqual(len(m11.match_gold([a,a],g)),1)
if __name__=='__main__':unittest.main()
