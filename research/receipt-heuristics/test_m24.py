import unittest
from m24 import *
class M24(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(normal(" A\t B\n"),"A B")
        self.assertEqual(normal("e\u0301"),"é")
        self.assertEqual(script("Arabic 123"),"en")
        self.assertEqual(script("العربية"),"ar")
        self.assertEqual(script("العربية shop"),"mix")
        self.assertEqual(script("١٢٣"),"other")
    def test_label_encoding(self):
        self.assertEqual(decode_label(b'["ABC", "123"]'),"ABC 123")
        with self.assertRaises(ValueError):decode_label(b'{"text":"x"}')
        with self.assertRaises(ValueError):decode_label(b'[42]')
    def test_num_metric(self):
        self.assertEqual(digits("١٢٫٣٤ 56"),["12.34","56"])
        self.assertEqual(score("١٢٫٣٤","12.34")["num_exact"],1)
        self.assertEqual(score("12 34","34 12")["num_exact"],0)
        self.assertEqual(score("12 34","12 34 01")["num_exact"],0)
        self.assertEqual(score("A B","")["ced"],3)
        self.assertEqual(score("A B","B A")["wed"],2)
        self.assertEqual(score("abc","ABC")["exact"],0)
    def test_source_stem(self):
        self.assertEqual(stem("test/id_line_3"),("test/id","line"))
        self.assertEqual(stem("test/id_total"),("test/id","total"))
        self.assertEqual(stem("test/id"),("test/id","other"))
    def test_privacy_conservative(self):
        self.assertTrue(contact("fake@example.invalid"))
        self.assertTrue(contact("123456789"))
        self.assertFalse(contact("12.99"))
    def test_blind_conf(self):
        # Selector cannot inspect independent accuracy fields.
        a={"confidence":80,"exact":0};b={"confidence":70,"exact":1}
        self.assertIs(pick(a,b),a)
        self.assertIs(pick(b,b),b)
    def test_determinism_and_parent_exclusion(self):
        xs=[]
        for s in ("en","ar","mix","other"):
            for i in range(40):xs.append({"k":f"{s}_{i}","root":f"{s}_{i}","kind":"line","script":s})
        for i in range(32):xs.append({"k":f"total_{i}","root":f"total_{i}","kind":"total","script":"other"})
        a=select(xs);b=select(list(reversed(xs)))
        self.assertEqual(a,b)
        self.assertEqual(len({x["root"] for x in a}),152)
if __name__=="__main__":unittest.main()
