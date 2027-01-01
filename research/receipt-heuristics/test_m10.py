import os,unittest
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import m10,korie_crop
class M10Tests(unittest.TestCase):
 def synthetic(self):
  im=Image.new('L',(760,480),255);d=ImageDraw.Draw(im);font=ImageFont.truetype('DejaVuSans.ttf',34)
  for y in (90,160,230,300):
   for s,x in [('Tea',30),('2',360),('10.00',550)]:d.text((x,y),s,fill=0,font=font)
  return im
 def test_pure_geometry(self):
  p=m10.bands(self.synthetic());self.assertGreaterEqual(len(p),4)
  for a,b in zip(p,p[1:]):self.assertLessEqual(a['box'][3],b['box'][1])
  s=m10.choose_bands(p,[],(760,480),limit=3);self.assertEqual(len(s),3);self.assertTrue(all(a[1] for a in s))
  self.assertEqual(m10.bands(Image.new('L',(200,200),255)),[])
 def tok(self,text,x,xx):return dict(text=text,x1=x,y1=20,x2=xx,y2=30)
 def test_merge(self):
  old=[self.tok('Tea',0,25),self.tok('2',50,60)]
  new=[self.tok('Tea',0,24),self.tok('10.00',80,110)]
  a,b,_,n=m10.merge_band(old,new,(0,10,120,40))
  self.assertEqual({t['text'] for t in b},{'Tea','2','10.00'});self.assertEqual(len(b),3)
  self.assertGreaterEqual(n,1)
 def test_conflict(self):
  old=[self.tok('12.00',40,80)];new=[self.tok('12.08',41,81)]
  _,b,_,_=m10.merge_band(old,new,(0,10,100,40));self.assertEqual(len(b),1)
 def test_numeric(self):
  self.assertEqual(korie_crop.numeric('1,250'),'1250');self.assertEqual(korie_crop.numeric('12.50'),'12.50')
  self.assertIsNone(korie_crop.numeric('1 250'));self.assertIsNone(korie_crop.numeric('x12.5'))
  self.assertIsNone(korie_crop.numeric('123456789012'));self.assertIsNone(korie_crop.numeric('12,50'))
 def test_actual_engine(self):
  tess=os.environ.get('TEST_TESSDATA')
  if not tess:self.skipTest('set TEST_TESSDATA')
  v,a=m10.acquire(self.synthetic(),Path(tess));self.assertEqual(set(v),set(m10.VIEWS))
  self.assertGreater(a['proposed'],0);self.assertLessEqual(a['crops'],8);self.assertFalse(a['crop_failures'])
  self.assertTrue(any(m10.m6.qmoney(t['text'])==1000 for view in v.values() for t in view['words']))
if __name__=='__main__':unittest.main()
