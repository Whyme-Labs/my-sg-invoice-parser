import unittest
import m14
from receiptbench_intake import exact_money,ordered_date
def view(words,size=(1000,1000)):
 return {'words':[dict(text=t,x1=x,y1=y,x2=x+w,y2=y+h) for t,x,y,w,h in words],'size':size}
class Test(unittest.TestCase):
 def test_parse(self):
  for a,b in [('123.00',12300),('1,234.56',123456),('12',1200),('-3.25',-325),('1,23',None),('1.234,56',None),('4.5',None),('mixed 1',None),('',None)]:
   self.assertEqual(exact_money(a),b)
  self.assertEqual(ordered_date('2025-03-04'),(2025,3,4))
  self.assertEqual(ordered_date('04/03/25'),(4,3,25))
  self.assertIsNone(ordered_date('2025-99-04'))
  self.assertIsNone(ordered_date('03/04-25'))
 def test_evidence(self):
  v=view([('Alpha',100,40,100,30),('Market',210,40,100,30),('Invoice',100,100,100,20),('No:',205,100,40,20),('00123',251,100,60,20),('Date:',100,140,40,20),('03/04/2025',150,140,150,20)])
  rr=m14.row_candidates(v)
  self.assertIn('alphamarket',{a[0] for a in rr['merchant']})
  self.assertIn('00123',{a[0] for a in rr['receipt_id']})
  self.assertIn('3/4/2025',{a[0] for a in rr['date']})
  self.assertNotIn('invoiceno00123',{a[0] for a in rr['merchant']})
 def test_same_region_corroboration(self):
  r1=view([('Alpha',100,40,100,30)])
  r2=view([('Alpha',100,200,100,30)])
  a=m14.aggregate({'block':r1,'crop':r2},True)
  b=m14.aggregate({'block':r1,'crop':r1},True)
  self.assertGreater(b['merchant']['alpha'],a['merchant']['alpha'])
  self.assertEqual(m14.aggregate({'block':r1,'crop':r2}),m14.aggregate({'block':r1}))
 def test_ambiguity(self):
  p={'merchant':{'a':1.,'b':.99},'date':{},'receipt_id':{'12':.95}}
  self.assertEqual(m14.predict(p,.9),{'merchant':None,'date':None,'receipt_id':'12'})
if __name__=='__main__':unittest.main()
