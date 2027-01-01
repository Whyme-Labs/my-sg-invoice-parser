import m7_headers as h
import unittest
class Headers(unittest.TestCase):
 def test_normalization(self):
  self.assertEqual(h.date('2026-12-31'),'2026/12/31')
  self.assertEqual(h.date('31/12/2026'),'31/12/2026')
  self.assertEqual(h.date('39/12/2026'),'')
  self.assertEqual(h.date('1/1/26'),'1/1/26')
  self.assertEqual(h.rid('Receipt no. 00123'),'00123')
  self.assertEqual(h.rid('not available'),'')
  self.assertEqual(h.merchant('ABC Super-market'),'abcsupermarket')
  self.assertEqual(h.rid('Invoice # 00019'),'00019')
  self.assertEqual(h.rid('3.45'),'')
 def test_candidates(self):
  words=[dict(text=t,x1=x,y1=y,x2=x+80,y2=y+10) for t,x,y in [('SHOP',0,0),('BLUE',90,0),('Receipt',0,20),('00123',90,20),('31/12/2026',90,40),('Total',0,60),('123.45',90,60)]]
  v={'words':words,'size':[250,100]};r=h.candidates({'views':{'block':v}})
  self.assertIn('shopblue',r['merchant'])
  self.assertIn('00123',r['receipt_id'])
  self.assertIn('31/12/2026',r['date'])
  self.assertNotIn('123',r['receipt_id'])
  self.assertNotIn('123.45',r['receipt_id'])
if __name__=='__main__':unittest.main()
