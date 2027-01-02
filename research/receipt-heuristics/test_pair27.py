import unittest
from pair27 import *
class PairTest(unittest.TestCase):
    def test_pairs_and_evidence(self):
        groups=[("f", [("Zovia", "owner", "rice snack", "1")]),("g",[("Noro","owner2","juice","2")])]
        r=m27.gen(groups,"train")
        fit,info=fit_pair(r,None)
        self.assertGreater(info["pairs"],0)
        self.assertEqual(info["families"],2)
        raw="New Brand rice snack 250g";c=choose(raw,fit,m27.brand_candidates(raw))
        self.assertEqual(c.raw,raw[c.a:c.b])
    def test_only_explicit_brand_rows_fit(self):
        r=m27.gen([("f",[("Zovia","owner","rice snack","1")])],"train")
        m1,a=fit_pair(r,None);m2,b=fit_pair(r+[("x","no explicit brand",{"Brand":set()})],None)
        self.assertEqual(a,b)
        self.assertTrue(np.array_equal(m1[1].coef_,m2[1].coef_))
    def test_empty_candidate_list(self):
        self.assertIsNone(choose("",None,[]))
if __name__=="__main__":unittest.main()
