import unittest,numpy as np
from PIL import Image,ImageDraw
from rectify22 import *
class Test(unittest.TestCase):
 def test_homography(self):
  d=[(0,0),(100,0),(100,150),(0,150)];s=[(20,15),(90,10),(110,170),(8,160)]
  T=homography(d,s)
  self.assertTrue(np.allclose([project(T,x) for x in d],s))
 def test_rotation(self):
  T,size=rotation_map(100,200,9)
  src=[project(T,x) for x in [(0,0),size]]
  self.assertGreaterEqual(size[0],100)
  p=project(T,(size[0]/2,size[1]/2));self.assertTrue(np.allclose(p,(50,100),atol=1))
 def test_identity(self):
  im=Image.new('RGB',(200,300),'white');q,r=paper_quad(im);self.assertIsNone(q)
 def test_deskew(self):
  im=Image.new('RGB',(300,450),'white');d=ImageDraw.Draw(im)
  for y in range(40,400,25):
   for x in range(20,280,14):d.rectangle((x,y,x+7,y+9),fill='black')
  im=im.rotate(7,expand=True,fillcolor='white');a,_,_=image_deskew(im)
  self.assertLess(abs(a+7),2)
 def test_provenance(self):
  w={'text':'a','x1':5,'y1':10,'x2':15,'y2':20};T=np.array([[2,0,3],[0,2,4],[0,0,1]])
  p=map_words([w],T,(100,100))[0];self.assertEqual(p['x1'],13);self.assertEqual(p['y2'],44)
if __name__=='__main__':unittest.main()
