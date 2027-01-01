import unittest
from m18 import merchant,total_anchor,pred,measure
def w(t,x,y,wd=40,ht=12):return dict(text=t,x1=x,y1=y,x2=x+wd,y2=y+ht)
class Test(unittest.TestCase):
 def test_merchant(self):
  v={'words':[w('ALPHA',10,10),w('MART',55,10),w('Tax',10,50),w('Invoice',55,50)],'size':[300,200]}
  p=merchant({'block':v})
  self.assertIn('alphamart',p);self.assertNotIn('taxinvoice',p)
 def test_total(self):
  v={'words':[w('Total',10,100),w('15.00',100,100),w('Cash',10,130),w('50.00',100,130)],'size':[300,200]}
  p=total_anchor({'block':v});self.assertIn(1500,p);self.assertNotIn(5000,p)
 def test_coherence(self):
  v={'words':[w('Alpha',10,10),w('Trading',10,23),w('Phone',10,50),w('99999',100,50)],'size':[300,200]}
  p=merchant({'block':v});self.assertIn('alphatrading',p);self.assertNotIn('alphaphone',p)
if __name__=='__main__':unittest.main()
