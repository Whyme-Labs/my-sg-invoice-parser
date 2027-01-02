import unittest
from m25 import *
def val(x,f):return canonical(f,x[f].value) if x[f] else None
class M25(unittest.TestCase):
 def test_weights(self):
  for x,w,u in [("Example flour 500g","5E+2g","g"),("طحين ٥٠٠ جم","5E+2g","g"),("Example milk 0.5 L","5E+2ml","l"),("حليب ٥٠٠مل","5E+2ml","ml"),("Item 250mg","0.25g","mg")]:
   p=detect(x,"strict");validate_evidence(x,p)
   self.assertEqual(val(p,"Weight"),w);self.assertEqual(val(p,"Unit"),u)
 def test_count_scope(self):
  for s in ["Example 12 x 50g","Example 50g x 12","12 قطعة Example 50g","Example pack of 12 50g","Example qty:12 50g","Example ١٢×٥٠جم"]:
   p=detect(s,"role");self.assertEqual(val(p,"Number of units"),"12",s);self.assertEqual(val(p,"Weight"),"5E+1g",s)
  for s in ["Example 500g","Example SKU X12","Example 12345","Example 15ج"]:
   self.assertIsNone(detect(s,"strict")["Number of units"])
 def test_ambiguity(self):
  p=detect("Example 50g 100g 12pcs 6pcs box bag","role")
  for f in ["Weight","Unit","Number of units","Pack"]:self.assertIsNone(p[f],f)
  q=detect("Example 50g 100g 12pcs 6pcs box bag","role_default")
  self.assertIsNone(q["Number of units"]);self.assertIsNone(q["Pack"])
 def test_default_distinct(self):
  p=detect("Example plain","role_default")
  self.assertEqual(p["Number of units"].status,"dataset_default");self.assertIsNone(p["Number of units"].span)
  self.assertIsNone(detect("Example plain","strict")["Number of units"])
 def test_price_scope(self):
  p=detect("Example 12 x 50g price: 2.50 total price: 30","strict")
  self.assertEqual(val(p,"Price"),"2.5");self.assertEqual(val(p,"T.Price"),"3E+1")
  p=detect("Example 12 x 50g total price: 30","strict")
  self.assertIsNone(p["Price"]);self.assertEqual(val(p,"T.Price"),"3E+1")
  p=detect("Example 50g price: 5 price: 6","strict");self.assertIsNone(p["Price"])
 def test_source_anchor(self):
  s="مِثال ١٢×٥٠جم"
  p=detect(s,"role");validate_evidence(s,p)
  self.assertEqual(actual_surface(p["Weight"],s),"٥٠جم")
  self.assertEqual(actual_surface(p["Number of units"],s),"١٢")
 def test_brand_hypothesis(self):
  p=detect("Example flour 500g","role")
  self.assertEqual(p["Brand"].status,"hypothesis");self.assertIsNone(detect("Example flour 500g","strict")["Brand"])
  p=detect("brand: Example Co 500g","strict")
  self.assertEqual(p["Brand"].status,"explicit");self.assertEqual(p["Brand"].value,"example co")
 def test_fraction_not_decimal(self):
  for mode in MODES:
   p=detect("Example ½ kg",mode);validate_evidence("Example ½ kg",p);self.assertIsNone(p["Weight"])
 def test_alias(self):
  self.assertEqual(canonical("Weight","500 gm"),canonical("Weight","0.5 kg"))
  self.assertNotEqual(canonical("Weight","500 g"),canonical("Weight","500 ml"))
  self.assertEqual(canonical("Pack","زجاجة"),canonical("Pack","bottle"))
  self.assertIsNone(detect("Example 15ج","strict")["Weight"])
if __name__=="__main__":unittest.main()
