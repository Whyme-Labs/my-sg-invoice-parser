"""KORIE author full-image archive intake, aggregate label-join diagnostics only."""
import zipfile,os,collections as C,csv,math,json,sys
from pathlib import Path
import m6,korie_crop
SHA='9ee798ddaea26a1727eba6956d78154c01fdd00242994ae1110fd7e979fbf66b'
def run(root,m10):
 assert m6.sha_file(root/'detection-test.zip')==SHA
 assert m6.sha_file(root/'ocr-test.zip')==korie_crop.SOURCE_SHA and m6.sha_file(root/'items_test.csv')==korie_crop.ITEMS_SHA
 with zipfile.ZipFile(root/'ocr-test.zip') as z:
  rows,seal=korie_crop.select(z);assert seal==json.loads((m10/'korie-seal.json').read_text());exposed={r[1] for r in rows}
 with zipfile.ZipFile(root/'detection-test.zip') as z:
  files=[x for x in z.infolist() if not x.is_dir()]
  assert not any(x.filename.startswith('/') or '..' in Path(x.filename).parts for x in files)
  imgs={Path(x.filename).stem for x in files if Path(x.filename).suffix.lower() in ('.jpg','.jpeg','.png')}
  lbl={Path(x.filename).stem for x in files if x.filename.endswith('.txt')}
  counts=C.Counter();bad=0;total=0;types=C.Counter(Path(x.filename).suffix.lower() for x in files)
  for f in files:
   if not f.filename.endswith('.txt'):continue
   for l in z.read(f).decode('utf-8-sig').splitlines():
    if not l.strip():continue
    total+=1;p=l.split()
    try:
     c=int(p[0]);v=list(map(float,p[1:]));counts[c]+=1
     if len(v)!=4 or any(not math.isfinite(a) or a<0 or a>1 for a in v) or v[2]<=0 or v[3]<=0:bad+=1
    except (IndexError,ValueError):bad+=1
 with open(root/'items_test.csv',encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
 ids={r['image_name'] for r in rr};joined=[r for r in rr if r['image_name'] in imgs]
 groups=ids&imgs
 remaining=[r for r in joined if r['image_name'] not in exposed]
 return dict(detection_source_sha=SHA,items_source_sha=korie_crop.ITEMS_SHA,crop_source_sha=korie_crop.SOURCE_SHA,archive_entries=len(files),types=dict(types),images=len(imgs),label_files=len(lbl),paired=len(imgs&lbl),unpaired=len(imgs^lbl),yolo_style_rows=total,class_codes={str(k):v for k,v in counts.items()},invalid_box_rows=bad,
  csv_rows=len(rr),csv_groups=len(ids),joined_groups=len(groups),joined_rows=len(joined),join_label_counts={k:sum(bool(r[k]) for r in joined) for k in ('Item_Name','Number of units','Price','Total Price')},m10_crop_parent_overlap=len(groups&exposed),remaining_exact_parent_groups=len(groups-exposed),remaining_join_rows=len(remaining),semantic_class_map_verified=False,raw_image_privacy_review_complete=False)
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,sort_keys=True))
