import unittest
from m23 import amount,ed,score,gate,crop_gold,overlap
from PIL import Image
class Test(unittest.TestCase):
    def test_amount(self):
        self.assertEqual(amount('£1,234.56','UK'),123456)
        self.assertEqual(amount('1.234,56€','DE'),123456)
        self.assertEqual(amount('1 234,56','FR'),123456)
        self.assertIsNone(amount('1,23.45','US'))
        self.assertIsNone(amount('1.234,56','US'))
        self.assertIsNone(amount('1234','DE'))
    def test_geom_only(self):
        g=[dict(text='19.99',x0=0,y0=0,x1=20,y1=10),dict(text='12.99',x0=22,y0=0,x1=42,y1=10)]
        a=[dict(text='12.99',box=[0,0,20,10]),dict(text='19.99',box=[22,0,42,10])]
        s=score(g,a,'US',1999)
        self.assertEqual((s['exact'],s['bag_exact'],s['total_reachable'],s['amount_exact']),(0,2,1,0))
    def test_no_fabrication(self):
        g=[dict(text='2.10',x0=0,y0=0,x1=20,y1=10)]
        s=score(g,[],'US',210)
        self.assertEqual((s['located'],s['edits'],s['total_reachable']),(0,4,0))
    def test_gate(self):
        self.assertTrue(gate(dict(words=[])))
        self.assertFalse(gate(dict(words=[dict(conf=90)]*20)))
        self.assertTrue(gate(dict(words=[dict(conf=90)]*12+[dict(conf=30)]*8)))
    def test_crop(self):
        self.assertIsNotNone(crop_gold(Image.new('RGB',(40,20),'white'),dict(x0=-2,y0=-1,x1=15,y1=5)))
        self.assertEqual(ed('abc','ac'),1)
        self.assertEqual(overlap([0,0,3,3],[4,0,7,3]),0)
if __name__=='__main__':unittest.main()
