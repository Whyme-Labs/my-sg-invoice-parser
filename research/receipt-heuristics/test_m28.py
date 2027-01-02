import unittest
import m28 as m
def g(s,b,k=0):return dict(m.make(s,b),label=k)
class Cases(unittest.TestCase):
 def test_total_roles(self):
  xs=[g('Subtotal',(10,80,40,90)),g('10.00',(60,80,90,90),17),g('Tax',(10,100,40,110)),g('0.60',(60,100,90,110),19),g('Total',(10,120,40,130)),g('10.60',(60,120,90,130),23)]
  p=m.classify(xs,100,150,'spatial');self.assertEqual(p,[0,17,0,19,0,23])
 def test_item_roles(self):
  xs=[g('Coffee',(5,50,30,60),11),g('2',(40,50,50,60),13),g('12.00',(60,50,90,60),15)]
  self.assertEqual(m.classify(xs,100,120,'spatial'),[11,13,15])
 def test_cash_not_total(self):
  xs=[g('Cash',(5,80,30,90)),g('100.00',(60,80,90,90))]
  self.assertEqual(m.classify(xs,100,100,'spatial'),[0,0])
 def test_far_label(self):
  xs=[g('Grand Total',(10,10,40,20)),g('10.00',(60,100,90,110))]
  self.assertEqual(m.classify(xs,100,150,'spatial'),[0,0])
 def test_wrong_role_fp_fn(self):
  c=m.counter();m.accum_ref(c,[g('1.00',(0,0,10,10),17)],[23])
  self.assertEqual(c[17],[0,0,1]);self.assertEqual(c[23],[0,1,0])
 def test_ocr_exact_and_role(self):
  c=m.counter();gold=[g('Coffee Beans',(0,0,100,20),11)]
  xs=[g('Coffee',(0,0,40,20)),g('Beans',(45,0,95,20))]
  m.accum_ocr(c,gold,xs,[11,11],m.align(xs,gold));self.assertEqual(c[11],[1,0,0])
  c=m.counter();xs[1]['text']='Bears';m.accum_ocr(c,gold,xs,[11,11],m.align(xs,gold));self.assertEqual(c[11],[0,1,1])
 def test_no_alignment_credit(self):
  c=m.counter();gold=[g('2',(0,0,10,10),13)]
  xs=[g('2',(20,20,30,30))];m.accum_ocr(c,gold,xs,[13],m.align(xs,gold));self.assertEqual(c[13],[0,1,1])
 def test_reconstructed_cells(self):
  xs=[g('Sub',(5,50,20,60)),g('Total',(22,50,40,60)),g('10.00',(60,50,90,60))]
  self.assertEqual(m.cell_predictions(xs,100,100),[0,0,17])
 def test_decimal_not_stripped(self):
  self.assertNotEqual(m.textnorm('1.00'),m.textnorm('100'))
 def test_component_bootstrap(self):
  a=m.counter();b=m.counter();a[11]=[0,1,1];b[11]=[1,0,0]
  self.assertEqual(m.ci_pair([a,a],[b,b]),[16.667,16.667])
  self.assertEqual(m.difference(b,a)[11],[1,-1,-1])
 def test_hash_bands(self):
  h=(1<<127)|42; z=h^1^2^4^8^16^32
  self.assertTrue(m.near(('a',h,0),('b',z,.05)))
  self.assertTrue(set(m.bands(h))&set(m.bands(z)))
  self.assertFalse(m.near(('a',h,0),('b',z,.2)))
if __name__=='__main__':unittest.main()
