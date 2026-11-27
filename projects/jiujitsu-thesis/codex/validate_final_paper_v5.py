import hashlib
import json
from pathlib import Path
import re
import zipfile
from lxml import etree as E
from pypdf import PdfReader

base=Path('output/paper_template_v5')
original=Path('D:/Assign/JIUJITSU/docs/paper_template_v4.docx')
edited=base/'paper_template_v5.docx'
final=base/'paper_template_v5_final2.docx'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
ns={'w':W[1:-1]}
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(original)=='5da751c9a56ab29c70d1d2a14520d4ae599fd2d8abf5d9a42471ab0de9288247'
with zipfile.ZipFile(original) as a, zipfile.ZipFile(edited) as b, zipfile.ZipFile(final) as c:
    ra=E.fromstring(a.read('word/document.xml'))
    rb=E.fromstring(b.read('word/document.xml'))
    rc=E.fromstring(c.read('word/document.xml'))
    assert rb.xpath('//w:t/text()',namespaces=ns)==rc.xpath('//w:t/text()',namespaces=ns)
    assert a.namelist()==c.namelist()
    unchanged_parts=[name for name in a.namelist() if name!='word/document.xml']
    assert all(a.read(name)==c.read(name) for name in unchanged_parts)
    originals=[t for t in ra.findall('.//'+W+'tbl') if t.find('./'+W+'tr/'+W+'tc/'+W+'tbl') is not None]
    wrappers=[t for t in rc.findall('.//'+W+'tbl') if t.find('./'+W+'tr/'+W+'tc/'+W+'tbl') is not None]
    assert len(wrappers)==7
    for old,new in zip(originals,wrappers):
        assert old.xpath('.//w:t/text()',namespaces=ns)==new.xpath('.//w:t/text()',namespaces=ns)
        assert new.find(W+'tblPr/'+W+'tblpPr') is None
        for run in new.find('./'+W+'tr/'+W+'tc/'+W+'tbl').findall('.//'+W+'r'):
            if run.find(W+'t') is not None:
                assert run.find(W+'rPr/'+W+'sz').get(W+'val')=='18'
    body=rc.find(W+'body')
    paras=body.findall(W+'p'); refstart=next(i for i,p in enumerate(paras) if ''.join(p.itertext()).startswith('7. 참고문헌'))
    references=[p for p in paras[refstart+1:] if p.find('.//'+W+'t') is not None]
    assert len(references)==40
    for p in references:
        for run in p.findall(W+'r'):
            if run.find(W+'t') is not None: assert run.find(W+'rPr/'+W+'sz').get(W+'val')=='18'
    sections=rc.findall('.//'+W+'sectPr')
    for s in sections:
        assert s.find(W+'pgSz').get(W+'w')=='11906'
        assert s.find(W+'pgSz').get(W+'h')=='16838'
        for side in ('top','bottom','left','right'): assert s.find(W+'pgMar').get(W+side)=='1134'
    assert body[-1].find(W+'cols').get(W+'num')=='2'
    assert len(rc.findall('.//'+W+'drawing'))==6
    count_sections=len(sections)
pdf=base/'native_v5_final2.pdf'
assert len(PdfReader(pdf).pages)==12
same_pages=[]
for i in range(1,13):
    if digest(base/'native_pages_final'/f'page-{i}.png')==digest(base/'native_pages_final2'/f'page-{i}.png'): same_pages.append(i)
assert same_pages==[1,2,3,4,5,7,8,9,10,11,12]
receipt=dict(original=str(original),original_sha256=digest(original),original_preserved=True,
    final_candidate=str(final.resolve()),final_sha256=digest(final),
    final_destination='D:/Assign/JIUJITSU/docs/paper_template_v5.docx',
    unchanged_zip_parts=len(unchanged_parts),table_data_preserved=True,images_preserved=True,
    data_tables=7,references=40,table_and_reference_font_pt=9,narrative_columns=2,
    full_width_table_bands=True,sections=count_sections,
    renderer='Hanword 2024 native PDF export',render_pdf_sha256=digest(pdf),pages=12,
    visual_review=dict(complete=True,inspected_pages=list(range(1,13)),
        exact_png_matches_to_previously_inspected_final=same_pages,reinspected_changed_pages=[6],
        overlap=False,clipped_table_values=False),
    changes=['Joined three accidentally split paragraphs','Normalized seven tables and forty references to 9pt',
        'Completed two bibliographic records and matched Zhao citation year',
        'Reflowed table and figure blocks to avoid floating overlaps and narrow table wrapping',
        'Kept heading 4.6 with its text at next column'],
    limitations=['Original raster figure assets retained; some small figure labels remain soft',
        'Bundled LibreOffice renderer unavailable; actual Hanword PDF used for layout verification'])
(base/'final_validation.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
