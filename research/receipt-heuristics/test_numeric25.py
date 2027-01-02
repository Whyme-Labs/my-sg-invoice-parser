import unittest
from numeric25 import score
class Numeric25(unittest.TestCase):
    def test_order_and_multiset(self):
        a=score("1 2","2 1")
        self.assertEqual(a["num_exact"],0);self.assertEqual(a["num_bag_exact"],1)
        b=score("1 1 2","1 2")
        self.assertEqual(b["num_bag_exact"],0);self.assertEqual(b["numeric_matched"],2)
    def test_arabic_decimal_sequence(self):
        a=score("١٢٫٣٤","12.34")
        self.assertEqual(a["num_exact"],1);self.assertEqual(a["num_bag_exact"],1)
if __name__=="__main__":unittest.main()
