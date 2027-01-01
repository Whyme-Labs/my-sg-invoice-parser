import m7,m6,unittest,copy
from PIL import Image,ImageDraw
from pathlib import Path
import os

class TestM7(unittest.TestCase):
 def row(self,i,split='s',sketch=None):
  return dict(sig=str(i),template=str(i),key=m6.H(str(i)),target={f:None for f in m7.FIELDS},sketch=set(sketch or ['row'+str(i)]),index=i,split=split)
 def test_seal_transitive(self):
  old=[self.row(1,'old')]
  new=[self.row(i,'new') for i in range(1,150)]
  new[1]['template']='1';new[2]['sig']='2'
  a,s=m7.freeze(old,new)
  self.assertEqual(s['quarantined'],3)
  self.assertEqual(len({r['key'] for v in a.values() for r in v}),sum(s['counts'].values()))
  self.assertNotIn(1,[r['index'] for v in a.values() for r in v])
  self.assertEqual(m7.freeze(old,new)[1],s)
 def test_near(self):
  a=self.row(1,sketch=list('abcdefghij'));b=self.row(2,sketch=list('abcdefghik'))
  self.assertTrue(m7.near(a,b))
  self.assertFalse(m7.near(a,self.row(4)))
 def sample(self):
  w=[dict(text=t,x1=x,y1=y,x2=x+60,y2=y+10) for t,x,y in [('subtotal',10,10),('12.00',150,10),('tax',10,30),('1.00',150,30),('total',10,50),('13.00',150,50),('cash',10,70),('20.00',150,70)]]
  v=dict(words=w,size=(240,100),failed=False,seconds=0.)
  return dict(target={'total_price':1300,'subtotal_price':1200,'tax_price':100},views={'block':v,'sparse':copy.deepcopy(v)})
 def test_candidate_contract(self):
  r=self.sample();v=m7.pool(r)
  self.assertEqual(set(v),{1200,100,1300,2000})
  f=m7.make_features(1300,v[1300]);self.assertEqual(f['views'],2);self.assertTrue(f['clean_total'])
  self.assertFalse(m7.make_features(1200,v[1200])['clean_total'])
  other=copy.deepcopy(r);other['target']['total_price']=999999
  self.assertEqual(m7.matrices([r])[0][1],m7.matrices([other])[0][1])
 def test_score_metrics(self):
  rows=m7.matrices([self.sample()])
  pred=m7.hand(rows);s=m7.stats(rows,pred,'total_price',.5)
  self.assertEqual(s['correct'],1);self.assertEqual(s['present'],1);self.assertEqual(s['reach'],1)
  self.assertEqual(m7.stats(rows,pred,'total_price',1.1)['accepted'],0)
  self.assertEqual(m7.blend(pred,pred,.5),pred)
 def test_real_ocr(self):
  tess=os.environ.get('TEST_TESSDATA')
  if not tess:self.skipTest('set TEST_TESSDATA to run OCR integration')
  from PIL import ImageFont
  im=Image.new('RGB',(700,200),'white');d=ImageDraw.Draw(im);d.text((25,60),'TOTAL 123.45',font=ImageFont.truetype('DejaVuSans.ttf',48),fill='black')
  v=m7.observe(im,Path(tess));self.assertTrue(all(not x['failed'] for x in v.values()))
  r=dict(target={},views=v);self.assertIn(12345,m7.pool(r))
if __name__=='__main__':unittest.main()
