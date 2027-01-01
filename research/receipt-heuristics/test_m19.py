import unittest
from m19 import name_evidence, union_rank, metrics
def w(t,x,y,wd=40,ht=12):return dict(text=t,x1=x,y1=y,x2=x+wd,y2=y+ht)
def view(words):return {'block':dict(words=words,size=[300,200])}
class Test(unittest.TestCase):
 def test_columns(self):
  p=name_evidence(view([w('Alpha',10,10),w('Mart',55,10),w('Date',200,10)]))
  self.assertIn('alphamart',p);self.assertNotIn('alphamartdate',p)
 def test_literal_prefix(self):
  p=name_evidence(view([w('Aster',10,10),w('Trading',55,10),w('Receipt',100,10)]))
  self.assertIn('astertrading',p);self.assertNotIn('astertradingreceipt',p)
 def test_union(self):
  p=union_rank(view([w('Alpha',10,10),w('Mart',55,10),w('Tax',10,50)]))
  self.assertTrue(set(p['base'])<=set(p['union']));self.assertTrue(set(p['coherent'])<=set(p['union']))
 def test_empty(self):
  self.assertEqual(metrics([(view([]),'alpha')])['metrics']['union']['accepted'],0)
if __name__=='__main__':unittest.main()
