import copy
import hashlib
import json
from pathlib import Path
import zipfile
from lxml import etree as E

base=Path('output/paper_template_v5')
source=base/'paper_template_v5_wide.docx'
target=base/'paper_template_v5_flow.docx'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
ns={'w':W[1:-1]}
def node(tag, **attrs):
    n=E.Element(W+tag)
    for k,v in attrs.items(): n.set(W+k,str(v))
    return n
with zipfile.ZipFile(source) as a:
    root=E.fromstring(a.read('word/document.xml'))
    body=root.find(W+'body'); original=list(body)
    texts=root.xpath('//w:t/text()',namespaces=ns)
    section=body[-1]
    def boundary(columns):
        p=node('p'); pr=node('pPr'); p.append(pr)
        pr.append(node('spacing',before=0,after=0,line=20,lineRule='exact'))
        mark=node('rPr'); mark.append(node('sz',val=2)); pr.append(mark)
        s=copy.deepcopy(section)
        s.find(W+'cols').set(W+'num',str(columns))
        s.find(W+'type').set(W+'val','continuous')
        pr.append(s)
        return p
    blocks=0
    for i,n in enumerate(original):
        if i==0 or n.tag!=W+'tbl': continue
        if original[i-1].tag!=W+'tbl': body.insert(body.index(n),boundary(2)); blocks+=1
        prop=n.find(W+'tblPr')
        for floating in prop.findall(W+'tblpPr'): prop.remove(floating)
        for overlap in prop.findall(W+'tblOverlap'): prop.remove(overlap)
        jc=prop.find(W+'jc')
        if jc is None: jc=node('jc'); prop.append(jc)
        jc.set(W+'val','center')
        # Keep each wrapper's caption, cells and picture together.
        for row in n.findall(W+'tr'):
            rp=row.find(W+'trPr')
            if rp is None: rp=node('trPr'); row.insert(0,rp)
            if rp.find(W+'cantSplit') is None: rp.append(node('cantSplit'))
        if original[i+1].tag!=W+'tbl': body.insert(body.index(n)+1,boundary(1))
    assert root.xpath('//w:t/text()',namespaces=ns)==texts
    xml=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with zipfile.ZipFile(target,'w') as b:
        for info in a.infolist(): b.writestr(info,xml if info.filename=='word/document.xml' else a.read(info.filename))
(base/'flow_iteration.json').write_text(json.dumps(dict(
    source=str(source.resolve()),output=str(target.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    full_width_blocks=blocks,body_columns=2,table_font_pt=9,text_unchanged=True,
    change='Inline figure/table bands with continuous single-column sections; two-column narrative resumes after each band'),indent=2),encoding='utf-8')
print(target.resolve())
