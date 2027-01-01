import unittest,os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import m9
class AcquisitionTests(unittest.TestCase):
 def test_mapping(self):
  self.assertEqual(m9.map_crop([dict(text='123',x1=10,y1=12,x2=20,y2=18)],(0,100,100,150),(200,100)),[dict(text='123',x1=5.,y1=106.,x2=10.,y2=109.)])
  self.assertEqual(m9.map_crop([dict(text='x',x1=-2,y1=0,x2=10,y2=4)],(0,100,100,150),(200,100)),[])
 def test_row_budget(self):
  words=[dict(text='rice',x1=10,y1=y,x2=45,y2=y+15) for y in range(10,590,30)]
  words += [dict(text='12.30',x1=90,y1=y,x2=130,y2=y+15) for y in range(10,590,30)]
  boxes=m9.row_targets(words,(160,600));self.assertEqual(len(boxes),6)
  for a,b in zip(sorted(boxes,key=lambda x:x[1]),sorted(boxes,key=lambda x:x[1])[1:]):self.assertLessEqual(a[3],b[1])
 def test_blank(self):
  im=Image.new('L',(100,200),255);v,a=m9.standardized(im);self.assertEqual(a,0);self.assertEqual(v.size,im.size)
  self.assertEqual(m9.row_targets([],im.size),[])
 def test_selector(self):
  p={'sparse':[dict(confidence={'x':.7})],'reread':[dict(confidence={'x':.9})]}
  self.assertEqual(m9.select(p,'reread:0.05'),'reread')
  self.assertEqual(m9.select(p,'reread:0.20'),'sparse')
  self.assertEqual(m9.select(p,'sparse'),'sparse')
 def test_actual_engine(self):
  tess=os.environ.get('TEST_TESSDATA')
  if not tess:self.skipTest('set TEST_TESSDATA')
  im=Image.new('RGB',(700,280),'white');d=ImageDraw.Draw(im);font=ImageFont.truetype('DejaVuSans.ttf',38)
  for y in (55,120):
   for t,x in [('Tea',20),('2',220),('5.00',350),('10.00',500)]:d.text((x,y),t,font=font,fill='black')
  views,a=m9.acquire(im,Path(tess));self.assertEqual(set(views),set(m9.VIEWS));self.assertLessEqual(a['crops'],6);self.assertEqual(a['crop_failures'],0)
  self.assertTrue(all(not views[v]['failed'] for v in m9.VIEWS));self.assertTrue(any(m9.m6.qmoney(t['text'])==1000 for v in views.values() for t in v['words']))
 def test_printed_quality(self):
  self.assertGreater(m9.row_quality([dict(text='rice'),dict(text='12.30')]),m9.row_quality([dict(text='|')]))
if __name__=='__main__':unittest.main()
