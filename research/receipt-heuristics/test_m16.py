import unittest
from m16 import field_pool,score
def w(t,x,y):return dict(text=t,x1=x,y1=y,x2=x+40,y2=y+10)
class Test(unittest.TestCase):
 def test_literal(self):
  views={'block':{'words':[w('Total',10,30),w('10.50',200,30),w('Tax',10,50),w('2.00',200,50)],'size':[300,100]}}
  p=field_pool(views)
  self.assertEqual(set(p),{1050,200})
  self.assertEqual(p[1050]['total:clean'],1)
  self.assertEqual(p[200]['negative:max'],1)
  self.assertNotIn(1250,p)
 def test_corroboration(self):
  v={'words':[w('Total',10,30),w('10.50',200,30)],'size':[300,100]}
  m={'words':[w('10.50',200,70)],'size':[300,100]}
  a=field_pool({'block':v,'sparse':m})
  self.assertEqual(a[1050]['views'],2);self.assertEqual(a[1050]['cross_same_row'],0)
  b=field_pool({'block':v,'sparse':v});self.assertEqual(b[1050]['cross_same_row'],1)
 def test_abstain(self):
  rows=[({'target':{'total_price':100}},{}),({'target':{'total_price':200}}, {})]
  p=[{100:.9,50:.89},{200:.7}]
  m=score(rows,p,.8,.04);self.assertEqual(m['accepted'],0)
  self.assertEqual(score(rows,p)['correct'],2)
if __name__=='__main__':unittest.main()
