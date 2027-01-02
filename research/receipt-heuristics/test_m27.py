import unittest
from m27 import *
class Test27(unittest.TestCase):
    def test_candidate_anchors(self):
        raw="3M A&B Ltd. - item 250g, pack of 6"
        cs=brand_candidates(raw)
        self.assertTrue(any(c.value=="3m a&b ltd" for c in cs))
        for c in cs:
            self.assertEqual(c.raw,raw[c.a:c.b])
            self.assertEqual(c.value,m26.normbrand(raw[c.a:c.b]))
    def test_lex_train_only(self):
        groups=[("a",[("Qorva","owner","blue crackers","000")])]
        b,p=lexicon(groups)
        self.assertEqual(b["qorva"],1);self.assertEqual(p["crackers"],1)
        self.assertEqual(b["heldbrand"],0)
    def test_omitted_not_default(self):
        rs=gen([("a",[("Zorva","owner","noodle","1")])],"test")
        self.assertEqual(len(rs),6)
        for fam,raw,g in rs:
            self.assertEqual(fam,"a")
            self.assertEqual(bool(g["Brand"]),"zorva" in raw.casefold())
        self.assertFalse(rs[-1][2]["Brand"])
    def test_template_sets_disjoint(self):
        a,b,c=(set(TEMPLATES[k]) for k in ("train","cal","test"))
        self.assertFalse(a&b or b&c or a&c)
    def test_feature_lex_ablation(self):
        raw="Zorva juice";c=next(c for c in brand_candidates(raw) if c.value=="zorva")
        a=features(raw,c,None);b=features(raw,c,(C.Counter({"zorva":4}),C.Counter({"juice":5})))
        self.assertTrue(set(a)<set(b));self.assertGreater(b["prior_first"],0)
    def test_null_and_score(self):
        rows=gen([("a",[("Zovia","owner","cracker","1")]),("b",[("Norah Greens","owner2","sauce","2")])],"train")
        model=fit_brand(rows,None);raw="unknown";p,score=choose_brand(raw,model)
        self.assertTrue(0<=score<=1)
        if p:self.assertEqual(p.raw,raw[p.a:p.b])
if __name__=="__main__":unittest.main()
