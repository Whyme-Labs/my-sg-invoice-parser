import unittest
from PIL import Image,ImageDraw
from m21 import *
def w(t,x,y):return dict(text=t,x1=x,y1=y,x2=x+40,y2=y+12)
class Test(unittest.TestCase):
 def test_iou(self):
  self.assertEqual(iou((0,0,10,10),(0,0,10,10)),1)
  self.assertEqual(iou((0,0,10,10),(10,0,20,10)),0)
 def test_pixel(self):
  im=Image.new('RGB',(300,500),'white');d=ImageDraw.Draw(im)
  for x in range(70,190,12):d.rectangle((x,40,x+5,52),fill='black')
  self.assertTrue(pixel_header(im))
 def test_cue(self):
  im=Image.new('RGB',(300,500),'white')
  p=proposals(im,{'block':dict(size=im.size,words=[w('TOPLAM',15,350),w('15,00',210,350),w('KDV',15,380),w('1,00',210,380)])})
  self.assertEqual(p['total_amount'][0][2],'total_cue');self.assertGreater(p['total_amount'][0][1][0],150)
 def test_bound(self):
  im=Image.new('RGB',(300,500),'white')
  p=proposals(im,{'b':dict(size=im.size,words=[w('ALPHA',10,30),w('MARKET',55,30)])})
  self.assertLessEqual(len(p['company']),2);self.assertTrue(p['company'])
if __name__=='__main__':unittest.main()
