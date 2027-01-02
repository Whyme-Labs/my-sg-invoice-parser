import unittest
from m26 import *
class TestM26(unittest.TestCase):
    def test_held_families(self):
        a,b,c=map(gen,("train","cal","test"))
        self.assertEqual((len(a),len(b),len(c)),(576,384,480))
        for x,y in ((a,b),(a,c),(b,c)):
            self.assertFalse({r[0] for r in x}&{r[0] for r in y})
            self.assertFalse({r[1] for r in x}&{r[1] for r in y})
            self.assertFalse({v for _,_,g in x for v in g["Brand"]}&{v for _,_,g in y for v in g["Brand"]})
    def test_gold_candidate_and_offsets(self):
        for split in ("train","cal","test"):
            for _,raw,g in gen(split):
                cs=extract(raw)
                for f,candidates in cs.items():
                    self.assertTrue(g[f]<={c.value for c in candidates})
                    for c in candidates:
                        self.assertEqual(c.raw,raw[c.a:c.b])
                        self.assertLess(c.a,c.b)
    def test_multiple_roles(self):
        raw="Lunexa Blend, ٦ x ٢٥٠ جم ; code 1234"
        cs=extract(raw)
        self.assertIn("6",{c.value for c in cs["Number of units"]})
        self.assertIn(m25.canonical("Weight","250g"),{c.value for c in cs["Weight"]})
        self.assertIn("lunexa blend",{c.value for c in cs["Brand"]})
    def test_external_gold_not_implicit(self):
        self.assertEqual(set_wdc("Brand",["Acme"]),{"acme"})
        self.assertEqual(set_wdc("Number of units",["pack of 6"]),{"6"})
        self.assertEqual(set_wdc("Number of units",["6 x 4"]),set())
        self.assertEqual(set_wdc("Weight",["one bottle"]),set())
        self.assertNotEqual(set_wdc("Weight",["8 fl oz"]),set_wdc("Weight",["8 oz"]))
    def test_prediction_anchor_and_unseen(self):
        models=fit(gen("train"))
        for raw in ["NeverSeen Blend 4 x 250g", "٢ ك من نوفار", "unknown 4 mm", ""]:
            result,cs=pred(raw,models)
            for f,(c,p,margin) in result.items():
                if c is not None:self.assertIn(c,cs[f])
                self.assertTrue(0<=p<=1)
                self.assertTrue(0<=margin<=1)
    def test_null_only_gate(self):
        m=fit(gen("train"));s=stats([("x","Mysterious words",{"Brand":{"mysterious"}})],m,1.01)
        self.assertEqual(s["selective_groups"],0)
        self.assertEqual(s["results"]["selective"]["Brand"]["predicted"],0)
if __name__=="__main__":unittest.main()
