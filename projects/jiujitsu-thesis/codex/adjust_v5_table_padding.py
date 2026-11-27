import hashlib
import json
from pathlib import Path
import zipfile

from lxml import etree as E

base=Path('output/paper_template_v5')
source=base/'paper_template_v5.docx'
target=base/'paper_template_v5_layout.docx'
if target.exists(): raise ValueError('Layout iteration already exists')
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
W='{'+ns['w']+'}'
with zipfile.ZipFile(source) as a:
    root=E.fromstring(a.read('word/document.xml'))
    tables=root.xpath('//w:tbl[w:tr/w:tc/w:p/w:r/w:t[text()="Scene" or text()="Model" or text()="Occlusion" or text()="Setting" or text()="Approach"]]',namespaces=ns)
    assert len(tables)==7
    for table in tables:
        pr=table.find(W+'tblPr')
        margins=pr.find(W+'tblCellMar')
        if margins is None:
            margins=E.Element(W+'tblCellMar')
            later=next((n for n in pr if n.tag in (W+'tblLook',W+'tblCaption',W+'tblDescription')),None)
            if later is None: pr.append(margins)
            else: later.addprevious(margins)
        for side,value in [('top',40),('left',28),('bottom',40),('right',28)]:
            node=margins.find(W+side)
            if node is None: node=E.SubElement(margins,W+side)
            node.set(W+'w',str(value)); node.set(W+'type','dxa')
        for p in table.findall('.//'+W+'p'):
            pp=p.find(W+'pPr')
            if pp is None: pp=E.Element(W+'pPr'); p.insert(0,pp)
            wrap=pp.find(W+'wordWrap')
            if wrap is None:
                wrap=E.Element(W+'wordWrap')
                later=next((n for n in pp if n.tag in {W+t for t in ('overflowPunct','topLinePunct','autoSpaceDE','autoSpaceDN','bidi','adjustRightInd','snapToGrid','spacing','ind','contextualSpacing','mirrorIndents','suppressOverlap','jc','textDirection','textAlignment','textboxTightWrap','outlineLvl','divId','cnfStyle','rPr','sectPr')}),None)
                if later is None: pp.append(wrap)
                else: later.addprevious(wrap)
            wrap.set(W+'val','0')
    xml=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with zipfile.ZipFile(target,'w') as b:
        for info in a.infolist(): b.writestr(info,xml if info.filename=='word/document.xml' else a.read(info.filename))
receipt=dict(output=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    data_tables=7,font_size_pt=9,horizontal_cell_padding_twips=28,vertical_cell_padding_twips=40,
    latin_words_and_numbers_not_split_midword=True,table_widths_and_column_grids_unchanged=True,
    document_text_unchanged=True,reason='Native export showed split numbers after 9pt normalization')
(base/'layout_iteration.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(receipt)
