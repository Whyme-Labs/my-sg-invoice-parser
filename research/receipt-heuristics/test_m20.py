import unittest
from m20 import money,in_box,decode_field,locale_total
def w(t,x,y):return dict(text=t,x1=x,y1=y,x2=x+30,y2=y+10)
class Test(unittest.TestCase):
 def test_money(self):
  for v in ('125,50','125.50','₺125,50','125,50 TL'):
   self.assertEqual(money(v),12550)
  self.assertEqual(money('1.125,50'),112550)
  self.assertIsNone(money('1.125'));self.assertIsNone(money('125'))
 def test_boxes(self):
  self.assertEqual(in_box([w('x',0,0),w('y',50,0)],(0,0,35,12)),[w('x',0,0)])
 def test_ambiguity(self):
  self.assertIsNone(decode_field([w('12,00',0,0),w('15,00',40,0)],'total_amount'))
 def test_locale_total(self):
  p=locale_total({'b':{'size':[300,200],'words':[w('TOPLAM',0,40),w('15,00',80,40),w('KDV',0,60),w('1,00',80,60)]}})
  self.assertGreater(p[1500],p[100])
if __name__=='__main__':unittest.main()
