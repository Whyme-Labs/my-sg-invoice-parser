import unittest,copy
import m8,m6,m7
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import os
class TestM8(unittest.TestCase):
 def test_contract(self):
  self.assertEqual(m8.qty('2x'),200);self.assertEqual(m8.qty('2 pcs'),200)
  self.assertEqual(m8.qty('0'),None);self.assertEqual(m8.qty('1,234'),None)
  self.assertEqual(m8.name('Green Tea!'),'green tea')
  self.assertEqual(m8.val('12.50','price'),1250)
  self.assertEqual(m8.gold_val(12.5,'price'),1250);self.assertEqual(m8.gold_val(2,'qty'),200)
  self.assertIsNone(m8.val(12.5,'price'));self.assertIsNone(m8.gold_val(1.234,'price'));self.assertIsNone(m8.gold_val(True,'price'))
  self.assertEqual(m8.menu({'gt_parse':{'menu':{'nm':'Green Tea','cnt':'2','price':'25.00'}}}),[{'name':'green tea','qty':200,'unit':None,'price':2500}])
 def sample(self):
  w=[dict(text=t,x1=x,y1=y,x2=x+50,y2=y+12) for t,x,y in [('Tea',5,15),('2',65,15),('5.00',125,15),('10.00',185,15),('Total',5,45),('10.00',185,45)]]
  view={'words':w,'size':[250,100],'seconds':0.,'failed':False}
  return dict(key='s',gold=[{'name':'tea','qty':200,'unit':500,'price':1000}],views={'block':view,'sparse':view},reference_boxes=[],source_size=[250,100])
 def test_align(self):
  t=('tea',5,15,55,27);ref=[dict(text='tea',box=[.02,.15,.22,.27],role='name')]
  self.assertEqual(m8.align(t,(250,100),ref),'name')
  self.assertIsNone(m8.align(t,(250,100),[]))
  self.assertIsNone(m8.align(t,(250,100),ref+[dict(ref[0],role='other')]))
 def test_hand_printed(self):
  r=self.sample();obs=m8.observations(r,'block')
  out=m8.reconstruct(obs,[],'hand',0.)
  self.assertEqual(out[0]['value'],r['gold'][0]);self.assertEqual(len(out),1)
  self.assertEqual(m8.metrics([r],[out])['tuple_metrics']['correct_tuples'],1)
  self.assertEqual(m8.metrics([r],[out])['record']['exact_record'],1)
  r2=copy.deepcopy(r);r2['gold']=[dict(r['gold'][0],price=999)]
  self.assertEqual(m8.observations(r2,'block'),obs)
  self.assertEqual(m8.reach([r],['block'])['price']['reachable'],1)
 def test_link_no_invention(self):
  r=self.sample();obs=m8.observations(r,'block');score=[{'name':1.},{'qty':1.},{'unit':1.},{'price':1.},{'other':1.},{'other':1.}]
  z=m8.reconstruct(obs,score,'linear',.8,True)
  self.assertEqual(z[0]['value'],r['gold'][0])
  self.assertFalse(m8.reconstruct(obs,[{'other':1.} for _ in score],'linear',.8,True))
  score[2]={'unit':.7,'other':.3};c={'name':.8,'qty':.8,'unit':.8,'price':.8}
  self.assertIsNone(m8.reconstruct(obs,score,'linear',c,False)[0]['value']['unit'])
  c['unit']=.6;self.assertEqual(m8.reconstruct(obs,score,'linear',c,False)[0]['value']['unit'],500)
 def test_ocr(self):
  tess=os.environ.get('TEST_TESSDATA')
  if not tess:self.skipTest('TEST_TESSDATA')
  im=Image.new('RGB',(700,220),'white');d=ImageDraw.Draw(im);font=ImageFont.truetype('DejaVuSans.ttf',36)
  for t,x in [('Tea',10),('2',220),('5.00',350),('10.00',500)]:d.text((x,50),t,font=font,fill='black')
  vv=m7.observe(im,Path(tess));self.assertTrue(all(not v['failed'] for v in vv.values()))
  r=dict(gold=[dict(name='tea',qty=200,unit=500,price=1000)],views=vv)
  self.assertGreaterEqual(m8.reach([r],('block','sparse'))['price']['reachable'],1)
if __name__=='__main__':unittest.main()
