import unittest
from m17 import targets,guard,measure
def w(t,x,y):return dict(text=t,x1=x,y1=y,x2=x+30,y2=y+10)
class Test(unittest.TestCase):
 def test_cue_bounding(self):
  v={'words':[w('Tax',10,10),w('Total',10,80),w('20.00',100,80)],'size':[200,100]}
  q=targets({'block':v,'sparse':v});self.assertEqual(len(q),1);self.assertTrue(q[0][1]<=.8<=q[0][3]);self.assertLessEqual(q[0][3],1)
 def test_fallback(self):
  v={'words':[w('Hello',10,10)],'size':[200,100]}
  self.assertEqual(targets({'block':v}),[(0.,.63,1.,1.)])
 def test_switch(self):
  self.assertEqual(guard({100:.85},{200:.81},'weak80'),100)
  self.assertEqual(guard({100:.55},{200:.85},'weak80'),200)
  self.assertEqual(guard({100:.55},{200:.70},'weak80'),100)
  self.assertEqual(guard({}, {200:.3},'weak80'),None)
  self.assertEqual(guard({100:.5},{100:.4},'margin'),100)
if __name__=='__main__':unittest.main()
