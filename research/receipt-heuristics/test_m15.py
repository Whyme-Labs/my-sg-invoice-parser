import unittest
from io import BytesIO
from PIL import Image,ImageDraw
from m15 import hash_image,bands,close,families,total_scan,detail_scan
def word(t,x,y,w=50,h=12):return dict(text=t,x1=x,y1=y,x2=x+w,y2=y+h)
class T(unittest.TestCase):
 def test_hash(self):
  a=Image.new('RGB',(80,160),'white');ImageDraw.Draw(a).rectangle((5,30,65,42),fill='black')
  b=BytesIO();a.save(b,format='PNG');x=hash_image(b.getvalue());self.assertIsNotNone(x[1])
  self.assertEqual(x,hash_image(b.getvalue()))
  y=x[1]^sum(1<<i for i in (0,18,36,54,72,90))
  self.assertTrue(set(bands(x[1]))&set(bands(y)))
  self.assertTrue(close(['a',*x],['b','other',y,x[2]]))
  self.assertFalse(close(['a',*x],['b','other',y,x[2]+.3]))
 def test_groups(self):
  rows=[['a',('merchant',),(),False,100,(1,2,2024),'other',[],[]],['b',('merchant',),(),False,100,(1,2,2024),'other',[],[]],['c',('different',),(),False,100,(1,2,2024),'other',[],[]]]
  f=[['a','s1',0,0],['b','s2',2**127,1],['c','s3',2**70-1,0]]
  eligible,a=families(rows,f,{'old':[['old','s1',0,0]]})
  self.assertEqual(eligible,[2]);self.assertEqual(a['quarantined_rows'],2)
 def test_numeric(self):
  v={'block':{'words':[word('Total',10,50),word('12.50',200,50),word('Change',10,80),word('100.00',200,80)],'size':[300,200]}}
  p=total_scan(v);self.assertGreater(p[1250],p[10000]);self.assertNotIn(('total',1250),detail_scan(v['block']['words']))
 def test_items(self):
  x=detail_scan([word('Coffee',10,20),word('4.25',150,20),word('Total',10,60),word('4.25',150,60)])
  self.assertEqual(x,[('coffee',425)])
if __name__=='__main__':unittest.main()
