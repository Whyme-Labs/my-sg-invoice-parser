from receipt import *
from benchmark import extract
from copy import deepcopy
import json
assert amount('Rp 25.000')==2500000
assert amount('RM12.60')==1260
assert amount('1,234.50')==123450
assert amount('1.234,50')==123450
assert amount('12,3456') is None
assert amount('123-456') is None
d=json.load(open('sample.json'));cs=candidates(d['words'],d['size'])
assert [baseline(cs,f) for f in FIELDS]==[1260,1200,60,2000,740]
# Change annotated category, is_key, grouping, gold fields, and source word order:
# geometry and candidate features must remain independent of semantic annotations.
def quad(w):
 return {'x1':w['x1'],'x2':w['x2'],'x3':w['x2'],'x4':w['x1'],'y1':w['y1'],'y2':w['y1'],'y3':w['y2'],'y4':w['y2']}
g={'meta':{'image_size':{'width':200,'height':160}},'gt_parse':{'total':{'total_price':'12.60'}},'valid_line':[{'category':'hidden','group_id':1,'words':[{'text':w['text'],'quad':quad(w),'row_id':1,'is_key':True} for w in d['words']]}]}
a=extract(g,'train');h=deepcopy(g);h['gt_parse']['total']['total_price']='20.00';h['valid_line'][0]['category']='poison';h['valid_line'][0]['words'].reverse()
for w in h['valid_line'][0]['words']:w.update(row_id=999,is_key=False)
b=extract(h,'train')
assert a['cs']==b['cs'] and a['target']!=b['target']
print('8 assertions passed')
