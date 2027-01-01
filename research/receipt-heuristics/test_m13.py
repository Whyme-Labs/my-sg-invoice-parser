import unittest
from m13 import *
def view(texts):
    return {'size':[100,100],'words':[dict(text=t,x1=x,y1=y,x2=x+8,y2=y+5) for t,x,y in texts]}
class Check(unittest.TestCase):
    def test_duplicate_quantity(self):
        s=[(0,'qty',100),(1,'qty',100)]
        self.assertEqual(match(s,physical([view([('1',1,1)])])),1)
        self.assertEqual(match(s,physical([view([('1',1,1),('1',1,15)])])),2)
    def test_equal_unit_line_total(self):
        s=[(0,'unit',200),(0,'price',200)]
        self.assertEqual(match(s,physical([view([('2',1,1)])])),1)
    def test_view_duplicate(self):
        a=view([('1',1,1)]);b=view([('1',2,1)])
        self.assertEqual(len(physical([a,b])),1)
    def test_conflicting_readings(self):
        a=view([('1',1,1)]);b=view([('2',1,1)])
        self.assertEqual(match([(0,'qty',100),(0,'unit',200)],physical([a,b])),1)
    def test_summary_coincidence(self):
        r={'gold':[dict(qty=100,unit=200,price=200)],'views':{}}
        v=view([('Total',1,1),('2',40,1)])
        self.assertEqual(match(slots(r),physical([v])),1)
        self.assertEqual(row_program(v),[])
    def test_triple(self):
        v=view([('상품',1,1),('2',35,1),('400',55,1),('800',75,1)])
        p=row_program(v)
        self.assertEqual([p[0]['value'][f] for f in FIELDS],[200,40000,80000])
        self.assertEqual(row_program(view([('상품',1,1),('2',35,1),('400',55,1),('799',75,1)])),[])
    def test_coordinate_frame(self):
        a=view([('1',1,1)]);b=dict(a,size=[200,200])
        with self.assertRaises(AssertionError):physical([a,b])
if __name__=='__main__':unittest.main()
