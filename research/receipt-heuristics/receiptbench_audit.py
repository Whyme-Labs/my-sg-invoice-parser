"""Local annotation-only schema/provenance audit; aggregate output only."""
import collections as C, json, zipfile, re, sys, unicodedata
from pathlib import Path, PurePosixPath
import pyarrow.parquet as pq
import m8,m7,m6,benchmark as b
SHA='5461ca86983ffbbafdd8480eea4cf773c734fa9ee84f3c5929eb88260790f6dd'
EXPECTED=set('type std_start_time orig_start_time std_end_time orig_end_time std_invoice_time orig_invoice_time place departure arrival std_curr orig_curr std_total orig_total seller_name seller_address invoice_number tax_number detail'.split())
CONTACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\d)(?:\d{4}[- ]?){3}\d{4}(?!\d)|(?<!\d)01[016789][- ]\d{3,4}[- ]\d{4}(?!\d)')
def val(s):
    return m8.name(s) if isinstance(s,str) else None
def names(items):
    return tuple(sorted(x for x in items if x))
def run(archive,old,new):
    assert m6.sha_file(archive)==SHA
    paths=[]
    for s,sha in b.SHA.items():
        p=next(old.glob(s+'*.parquet'));assert m6.sha_file(p)==sha;paths.append(p)
    p=new/m7.FILE;assert m6.sha_file(p)==m7.SHA;paths.append(p)
    for f,sha in m8.FILES.items():
        p=new/f;assert m6.sha_file(p)==sha;paths.append(p)
    ix=C.Counter();n=0
    for p in paths:
        for row in pq.read_table(p,columns=['ground_truth']).to_pylist():
            gs=m8.menu(json.loads(row['ground_truth']))
            g=names(x['name'] for x in gs)
            if g:ix[g]+=1
            n+=1
    assert n==1000
    stats=C.Counter();field=C.Counter();types=C.Counter();detail_keys=C.Counter();amount_type=C.Counter();signature=C.Counter()
    with zipfile.ZipFile(archive) as z:
        infos=[i for i in z.infolist() if not i.is_dir()]
        assert not any(PurePosixPath(i.filename).is_absolute() or '..' in PurePosixPath(i.filename).parts for i in infos)
        stats['archive_files']=len(infos)
        for info in infos:
            p=PurePosixPath(info.filename)
            if p.parts[0]=='__MACOSX':stats['mac_metadata_ignored']+=1;continue
            if p.suffix!='.json':stats['nonjson_ignored']+=1;continue
            assert info.file_size<=1_000_000
            try:d=json.loads(z.read(info))
            except (ValueError,UnicodeError):stats['invalid_json']+=1;continue
            stats['json_parsed']+=1
            if not isinstance(d,dict) or set(d)!=EXPECTED:stats['schema_mismatch']+=1;continue
            stats['exact_schema']+=1
            for k,v in d.items():
                field[k]+=bool(v)
                types[k+':'+type(v).__name__]+=1
            if any(CONTACT.search(str(v)) for v in d.values()):stats['contact_like_patterns_any_field']+=1
            if not isinstance(d['detail'],list):stats['detail_nonlist']+=1;continue
            items=[]
            for item in d['detail']:
                stats['detail_rows']+=1
                if not isinstance(item,dict):stats['detail_not_object']+=1;continue
                for k in item:detail_keys[k]+=1
                items.append(val(item.get('content')))
                a=item.get('amount');amount_type[type(a).__name__]+=1
                stats['detail_nonempty_amount']+=bool(a)
                stats['detail_has_quantity_key']+=any(k in item for k in ('qty','quantity','count'))
                stats['detail_has_unit_price_key']+=any(k in item for k in ('unit_price','unitprice','price_per_unit'))
            g=names(items)
            if g:
                signature[g]+=1;stats['nonempty_name_roster']+=1
                stats['name_roster_matches_cord']+=g in ix
                if len(g)>=2:
                    stats['multi_name_roster']+=1;stats['multi_name_roster_matches_cord']+=g in ix
            if d['std_total']:stats['std_total_nonempty']+=1
            if d['orig_total']:stats['orig_total_nonempty']+=1
    stats['within_release_multi_roster_repeat_rows']=sum(v for k,v in signature.items() if len(k)>=2 and v>1)
    stats['within_release_unique_nonempty_roster']=len(signature)
    return dict(source_sha=SHA,cord_count=n,stats=dict(stats),field_nonempty=dict(field),field_types=dict(types),detail_key_counts=dict(detail_keys),detail_amount_types=dict(amount_type))
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=2))
