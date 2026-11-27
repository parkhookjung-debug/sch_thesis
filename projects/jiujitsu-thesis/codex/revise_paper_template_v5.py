"""Patch only document.xml; retain the original v4 and all other ZIP parts."""
import copy
import hashlib
import json
from pathlib import Path
import re
import zipfile

from lxml import etree as E

SOURCE=Path('D:/Assign/JIUJITSU/docs/paper_template_v4.docx')
OUT=Path('output/paper_template_v5')
TARGET=OUT/'paper_template_v5.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W}


def q(name): return '{'+W+'}'+name
def text(p): return ''.join(p.itertext()) if p is None else ''.join(p.xpath('.//w:t/text()',namespaces=NS))
def digest(data): return hashlib.sha256(data).hexdigest()


def ensure(parent,name,before=()):
    node=parent.find(q(name))
    if node is None:
        node=E.Element(q(name))
        following=next((n for n in parent if n.tag in {q(t) for t in before}),None)
        if following is None: parent.append(node)
        else: following.addprevious(node)
    return node


def nine_point_run(run):
    pr=run.find(q('rPr'))
    if pr is None: pr=E.Element(q('rPr')); run.insert(0,pr)
    ensure(pr,'sz',('szCs','highlight','u','effect','bdr','shd','fitText','vertAlign','rtl','cs','em','lang')).set(q('val'),'18')
    if pr.find(q('szCs')) is not None: pr.find(q('szCs')).set(q('val'),'18')
    ensure(pr,'spacing',('w','kern','position','sz','szCs','highlight','u','effect','bdr','shd','fitText','vertAlign','rtl','cs','em','lang')).set(q('val'),'4')


def join_paragraph(body,end,start,separator):
    paragraphs=body.findall(q('p'))
    pairs=[(a,b) for a,b in zip(paragraphs,paragraphs[1:]) if text(a).endswith(end) and text(b).startswith(start)]
    if len(pairs)!=1: raise ValueError('Ambiguous continuation: '+end+'/'+start)
    first,second=pairs[0]
    if separator:
        nodes=first.findall('.//'+q('t'))
        nodes[-1].text=(nodes[-1].text or '')+separator
        nodes[-1].set('{http://www.w3.org/XML/1998/namespace}space','preserve')
    for child in list(second):
        if child.tag!=q('pPr'): first.append(child)
    body.remove(second)


def replace_once(root,old,new):
    found=0
    for node in root.findall('.//'+q('t')):
        if old in (node.text or ''):
            found+=node.text.count(old); node.text=node.text.replace(old,new)
    if found!=1: raise ValueError(f'Expected one match for {old!r}; got {found}')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if TARGET.exists(): raise ValueError('v5 already exists; do not overwrite')
    original_bytes=SOURCE.read_bytes()
    zhao=json.loads((OUT/'zhao_crossref.json').read_text('utf-8'))
    assert (zhao['volume'],zhao['issue'],zhao['page'])==('31','4','1555-1568')
    assert zhao['published-print']['date-parts'][0][0]==2021
    with zipfile.ZipFile(SOURCE) as archive:
        parts={n:archive.read(n) for n in archive.namelist()}
        root=E.fromstring(parts['word/document.xml']); before=copy.deepcopy(root)
        body=root.find(q('body')); joins=[]
        for end,start,separator in [('선수','별 몸 박스',''),('사람 단위로','평균하므로',' '),('정답에 기반','한 탐색적','')]:
            join_paragraph(body,end,start,separator); joins.append(dict(end=end,start=start,separator=separator))
        refs=[p for p in body.findall(q('p')) if p.xpath('./w:pPr/w:ind[@w:hanging="600"]',namespaces=NS)]
        if len(refs)!=40: raise ValueError('Reference inventory changed')
        for p in refs:
            for run in p.findall(q('r')):
                if text(run): nine_point_run(run)
        # Nested data tables are separate from the borderless figure/caption wrappers.
        data_tables=root.xpath('//w:tbl[w:tr/w:tc/w:p/w:r/w:t[text()="Scene" or text()="Model" or text()="Occlusion" or text()="Setting" or text()="Approach"]]',namespaces=NS)
        if len(data_tables)!=7: raise ValueError('Expected seven data tables')
        table_runs=0
        for table in data_tables:
            for run in table.findall('.//'+q('r')):
                if text(run): nine_point_run(run); table_runs+=1
        replace_once(root,'Zhao et al., 2020','Zhao et al., 2021')
        old_zhao='Zhao, L.; Xu, J.; Gong, C.; Yang, J.; Zuo, W.; Gao, X. (2020) Learning to acquire the quality of human pose estimation, IEEE Trans. Circuits Syst. Video Technol..'
        new_zhao='Zhao, L.; Xu, J.; Gong, C.; Yang, J.; Zuo, W.; Gao, X. (2021) Learning to acquire the quality of human pose estimation, IEEE Trans. Circuits Syst. Video Technol., 31(4), 1555-1568, doi:10.1109/TCSVT.2020.3005522.'
        replace_once(root,old_zhao,new_zhao)
        old_tassy='Tassybayev, D.; Dadabayev, O.; Savitskii, V. (2026) Development of a real-time automated wrestling match analysis system based on YOLO26x-pose and athlete re-identification, Sport Science Research, 6(1).'
        new_tassy=old_tassy[:-1]+', 60-69, doi:10.62931/2959-6335_2026_1_60.'
        replace_once(root,old_tassy,new_tassy)
        # Verify narrative text independently of floating table insertion order.
        old_narrative='\n'.join(text(p) for p in before.find(q('body')).findall(q('p')))
        expected=old_narrative.replace('선수\n별 몸 박스','선수별 몸 박스').replace('사람 단위로\n평균하므로','사람 단위로 평균하므로').replace('정답에 기반\n한 탐색적','정답에 기반한 탐색적')
        expected=expected.replace('Zhao et al., 2020','Zhao et al., 2021').replace(old_zhao,new_zhao).replace(old_tassy,new_tassy)
        if '\n'.join(text(p) for p in body.findall(q('p')))!=expected: raise ValueError('Unexpected narrative change')
        for query in ('//w:drawing','//w:sectPr','//w:tblPr','//w:tblGrid','//w:tcPr'):
            a=[E.tostring(n) for n in before.xpath(query,namespaces=NS)]
            b=[E.tostring(n) for n in root.xpath(query,namespaces=NS)]
            if a!=b: raise ValueError('Preserve-only structure changed: '+query)
        new_xml=E.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
        with zipfile.ZipFile(TARGET,'w') as result:
            for info in archive.infolist():
                result.writestr(info,new_xml if info.filename=='word/document.xml' else parts[info.filename])
    if SOURCE.read_bytes()!=original_bytes: raise ValueError('Original v4 changed')
    with zipfile.ZipFile(TARGET) as result:
        changed=[n for n,data in parts.items() if result.read(n)!=data]
        if changed!=['word/document.xml']: raise ValueError('Unexpected ZIP part changes')
    receipt=dict(source=str(SOURCE),source_sha256=digest(original_bytes),output=str(TARGET.resolve()),
        output_sha256=digest(TARGET.read_bytes()),changed_zip_parts=changed,joined_paragraphs=joins,
        reference_paragraphs_set_to_9pt=len(refs),data_tables_set_to_9pt=len(data_tables),table_runs_updated=table_runs,
        footnotes_and_images_unchanged=True,research_result_numbers_unchanged=True,
        figure_and_table_positions_preserved=True,body_citation_year_corrected='Zhao et al., 2021',
        references=[dict(author='Zhao',year=2021,volume='31',issue='4',pages='1555-1568',
                         source='https://api.crossref.org/works/10.1109/TCSVT.2020.3005522'),
                    dict(author='Tassybayev',year=2026,pages='60-69',
                         source='https://sci.journal.knus.edu.kz/index.php/journal/en/article/download/72/36/521')],
        visual_layout_verified=False)
    (OUT/'edit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': main()
