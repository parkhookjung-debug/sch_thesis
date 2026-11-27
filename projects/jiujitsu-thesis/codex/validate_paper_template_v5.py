import hashlib
import json
from pathlib import Path
import zipfile

from docx import Document
from lxml import etree as E

BASE=Path('output/paper_template_v5')
receipt=json.loads((BASE/'edit_receipt.json').read_text('utf-8'))
source=Path(receipt['source']); output=BASE/'paper_template_v5.docx'
assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['source_sha256']
assert hashlib.sha256(output.read_bytes()).hexdigest()==receipt['output_sha256']
doc=Document(output)
refs=doc.paragraphs[-40:]
assert all(r.font.size.pt==9 for p in refs for r in p.runs if r.text)
inner=[table for outer in doc.tables for row in outer.rows for cell in row.cells for table in cell.tables]
assert len(inner)==7
assert all(r.font.size.pt==9 for table in inner for row in table.rows for cell in row.cells
           for p in cell.paragraphs for r in p.runs if r.text)
assert len(doc.sections)==2 and len(doc.tables)==14
for s in doc.sections:
    assert abs(s.page_width.mm-210)<0.02 and abs(s.page_height.mm-297)<0.02
    assert all(abs(v.mm-20)<0.02 for v in (s.left_margin,s.right_margin,s.top_margin,s.bottom_margin))
assert not any(p.text.startswith(('별 몸 박스','한 탐색적','평균하므로')) for p in doc.paragraphs)
body='\n'.join(p.text for p in doc.paragraphs)
assert '선수별 몸 박스' in body and '사람 단위로 평균하므로' in body and '정답에 기반한 탐색적' in body
assert 'Zhao et al., 2020' not in body and 'Zhao et al., 2021' in body
assert '31(4), 1555-1568' in body and '6(1), 60-69' in body and 'Technol..' not in body
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
with zipfile.ZipFile(source) as a,zipfile.ZipFile(output) as b:
    assert b.testzip() is None and a.namelist()==b.namelist()
    changed=[n for n in a.namelist() if a.read(n)!=b.read(n)]
    assert changed==['word/document.xml']
    old=E.fromstring(a.read(changed[0])); new=E.fromstring(b.read(changed[0]))
    for query in ('//w:drawing','//w:sectPr','//w:tblPr','//w:tblGrid','//w:tcPr'):
        assert [E.tostring(n) for n in old.xpath(query,namespaces=ns)]==[E.tostring(n) for n in new.xpath(query,namespaces=ns)]
result=dict(source_v4_unchanged=True,zip_integrity=True,only_document_xml_changed=True,
    nested_data_tables_9pt=7,reference_paragraphs_9pt=40,paragraph_joins=3,
    reference_metadata_completed=2,body_citation_year_synchronized=True,
    section_and_float_geometry_unchanged=True,all_other_parts_byte_identical=True,
    actual_rendered_layout_verified=False)
(BASE/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
