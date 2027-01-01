import unittest
from PIL import Image
import m12
class M12Tests(unittest.TestCase):
 def test_numeric_contract(self):
  self.assertEqual(m12.val('1,250','price'),125000);self.assertEqual(m12.val('2','qty'),200)
  self.assertEqual(m12.val('2.25','qty'),225);self.assertIsNone(m12.val('12,50','price'));self.assertIsNone(m12.val('12원','price'))
 def test_compound_name(self):
  self.assertEqual(m12.derived_name('12 차, 2, 100, 200'),'12 차')
  self.assertIsNone(m12.derived_name('차, 녹색'));self.assertIsNone(m12.derived_name('차'))
 def test_printed_only(self):
  v={'words':[dict(text='차',x1=10,y1=10,x2=40,y2=30),dict(text='2',x1=80,y1=10,x2=90,y2=30),dict(text='1,000',x1=120,y1=10,x2=160,y2=30),dict(text='2,000',x1=200,y1=10,x2=240,y2=30)]}
  p=m12.korean_hand(v);self.assertEqual(p[0]['value'],dict(name='차',qty=200,unit=100000,price=200000))
  v['words'].pop(1);p=m12.korean_hand(v);self.assertIsNone(p[0]['value']['qty']);self.assertIsNone(p[0]['value']['unit'])
 def test_summary_excluded(self):
  v={'words':[dict(text='합계',x1=10,y1=10,x2=40,y2=30),dict(text='2,000',x1=200,y1=10,x2=240,y2=30)]}
  self.assertEqual(m12.korean_hand(v),[])
 def test_fast_reach_equivalent(self):
  v={'words':[dict(text='차',x1=10,y1=10,x2=40,y2=30),dict(text='2',x1=80,y1=10,x2=90,y2=30),dict(text='1,000',x1=120,y1=10,x2=160,y2=30)],'size':[300,100]}
  rr=[dict(gold=[dict(name='차',qty=200,unit=None,price=100000)],views={'block':v})]
  self.assertEqual(m12.reach_fast(rr,('block',)),m12.m8.reach(rr,('block',)))
 def test_hash(self):
  self.assertEqual(m12.dhash(Image.new('L',(200,400),255)),m12.dhash(Image.new('L',(400,800),255)))
if __name__=='__main__':unittest.main()
