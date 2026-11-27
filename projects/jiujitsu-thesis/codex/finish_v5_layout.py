from pathlib import Path
import re
import zipfile
from lxml import etree as E

base=Path('output/paper_template_v5')
src=base/'paper_template_v5_flow.docx'
dest=base/'paper_template_v5_final2.docx'
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
ns={'w':W[1:-1]}
with zipfile.ZipFile(src) as a:
    root=E.fromstring(a.read('word/document.xml'))
    for p in root.findall('.//'+W+'p'):
        text=''.join(p.xpath('.//w:t/text()',namespaces=ns))
        heading=len(text)<60 and bool(re.match(r'^\d+\.(?:\d+)?\s',text))
        caption=bool(re.match(r'^(Fig\. \d+\.|Table \d+\.)',text))
        if not (heading or caption): continue
        pr=p.find(W+'pPr')
        if pr is None: pr=E.Element(W+'pPr'); p.insert(0,pr)
        if heading:
            kn=pr.find(W+'keepNext')
            if kn is None: kn=E.SubElement(pr,W+'keepNext')
            kn.set(W+'val','1')
            pr.remove(kn); pr.insert(0,kn)
        if text.startswith('4.6 '):
            # Hanword balances this short section across columns without honoring
            # keep-with-next. Start this heading explicitly in the next column.
            run=E.Element(W+'r'); br=E.SubElement(run,W+'br'); br.set(W+'type','column')
            p.insert(p.index(pr)+1,run)
        if caption:
            jc=pr.find(W+'jc')
            if jc is None: jc=E.SubElement(pr,W+'jc')
            jc.set(W+'val','left')
    assert root.xpath('//w:t/text()',namespaces=ns)==E.fromstring(a.read('word/document.xml')).xpath('//w:t/text()',namespaces=ns)
    xml=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
    with zipfile.ZipFile(dest,'w') as b:
        for info in a.infolist(): b.writestr(info,xml if info.filename=='word/document.xml' else a.read(info.filename))
print(dest.resolve())
