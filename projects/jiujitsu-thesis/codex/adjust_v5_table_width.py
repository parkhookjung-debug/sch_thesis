import hashlib
import json
from pathlib import Path
import zipfile
from lxml import etree as E

base=Path('output/paper_template_v5')
source=base/'paper_template_v5_layout.docx'
target=base/'paper_template_v5_wide.docx'
if target.exists(): raise ValueError('Wide iteration exists')
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
ns={'w':W[1:-1]}
with zipfile.ZipFile(source) as a:
    root=E.fromstring(a.read('word/document.xml'))
    original_text=root.xpath('//w:t/text()',namespaces=ns)
    outer=[]
    for table in root.findall('.//'+W+'tbl'):
        nested=table.findall('./'+W+'tr/'+W+'tc/'+W+'tbl')
        if nested: outer.append((table,nested[0]))
    assert len(outer)==7
    full_width=9637  # 170 mm, rounded to the DOCX twentieth-point grid.
    for wrapper,table in outer:
        pr=wrapper.find(W+'tblPr')
        position=pr.find(W+'tblpPr')
        assert position is not None
        position.set(W+'horzAnchor','margin'); position.set(W+'tblpXSpec','left')
        pr.find(W+'tblW').set(W+'w',str(full_width))
        for cell in wrapper.findall('./'+W+'tr/'+W+'tc'):
            cell.find(W+'tcPr/'+W+'tcW').set(W+'w',str(full_width))
        for column in wrapper.findall('./'+W+'tblGrid/'+W+'gridCol'):
            column.set(W+'w',str(full_width))
        grid=table.findall('./'+W+'tblGrid/'+W+'gridCol')
        widths=[int(n.get(W+'w')) for n in grid]
        scaled=[round(v*full_width/sum(widths)) for v in widths]
        scaled[-1]+=full_width-sum(scaled)
        table.find(W+'tblPr/'+W+'tblW').set(W+'w',str(full_width))
        for node,width in zip(grid,scaled): node.set(W+'w',str(width))
        for row in table.findall(W+'tr'):
            for cell,width in zip(row.findall(W+'tc'),scaled):
                cell.find(W+'tcPr/'+W+'tcW').set(W+'w',str(width))
    assert root.xpath('//w:t/text()',namespaces=ns)==original_text
    xml=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with zipfile.ZipFile(target,'w') as b:
        for info in a.infolist(): b.writestr(info,xml if info.filename=='word/document.xml' else a.read(info.filename))
(base/'wide_iteration.json').write_text(json.dumps(dict(
    source=str(source.resolve()),output=str(target.resolve()),
    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),tables=7,table_width_mm=170,
    body_columns_unchanged=True,figure_positions_unchanged=True,font_size_pt=9,
    reason='Full-width data tables avoid split model names, headers, and confidence intervals at 9pt'),indent=2),encoding='utf-8')
print(str(target.resolve()))
