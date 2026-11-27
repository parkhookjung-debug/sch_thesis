"""Source-derived Word staging, native HWP typography and native PDF layout."""
from pathlib import Path
import copy,hashlib,json,os,re,shutil,sys,time
ROOT=Path(__file__).parent;TMP=ROOT/'tmp/v7_review_20261114';OUT=ROOT/'output/paper_template_v7_revised_20261114'
sys.path.insert(0,str(TMP/'python_deps'));sys.path.insert(0,str(TMP/'builder'))
import pymupdf as fitz
sys.modules['fitz']=fitz
from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.shared import Pt
from docx.oxml.ns import qn
import paper_tpl_v4_render as R
import paper_tpl_v6_hwp as V
import paper_tpl_v4_place as P
from patch_hwpx_template_20261114 import patch
sys.stdout.reconfigure(encoding='utf-8')
R.D=OUT;R.NAME='paper_template_v7_revised';R.MYEONG='함초롬바탕';R.GOTHIC='함초롬돋움'
SOURCE=Path('D:/Assign/JIUJITSU/docs/paper_template_v7.docx')
source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
_pf=R.para_fmt;_runs=R.runs
def para_fmt(p,indent=True):
    _pf(p,indent);p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.EXACTLY;p.paragraph_format.line_spacing=Pt(13.05)
R.para_fmt=para_fmt
def runs(p,s,size=9,**k):
    if s.startswith('RTMO→') and len(s)<30:s=s.replace('→','→\n',1)
    if size==7.5 and 'mask-conditioned' in s:s=s.replace('mask-conditioned','mask-\nconditioned')
    return _runs(p,s,9 if size==7.5 else size,**k)
R.runs=runs
def column_widths(rows):
    first=rows[0][0]
    if first=='Scene':return [22,13,13,18,14]
    if first=='Occlusion':return [24,11,23,11,11]
    if first=='Setting':return [24,27,10,9,10]
    if first=='Approach':return [23,35,22]
    if first=='Model' and len(rows[0])==5:return [24,27,10,9,10]
    if first=='Model' and rows[0][1].startswith('Median'):return [18,17,26,19]
    if first=='Model' and rows[0][1]=='Mod. AP':return [18,14,17,31]
    raise ValueError(rows[0])
R.col_widths=column_widths
# Work from the source package, keeping its styles, theme and unrelated parts.
def document_from_source():
    d=Document(SOURCE)
    for node in list(d._element.body):
        if node.tag!=qn('w:sectPr'):d._element.body.remove(node)
    return d
R.Document=document_from_source
server=TMP/'server';passes=TMP/'passes';passes.mkdir(exist_ok=True)
sequence=0
def native(source,outputs):
    global sequence
    sequence+=1;job=dict(id=f'job_{sequence}_{time.time_ns()}',input=str(Path(source).resolve()),outputs=[dict(path=str(Path(p).resolve()),format=f) for p,f in outputs])
    if (server/'job.json').exists():raise RuntimeError('Previous native job still pending')
    temp=server/'pending.json';temp.write_text(json.dumps(job,ensure_ascii=False),encoding='utf-8-sig');temp.replace(server/'job.json')
    started=time.monotonic()
    while True:
        result=server/'result.json'
        if result.exists():
            try:r=json.loads(result.read_text(encoding='utf-8-sig'))
            except (ValueError,OSError):r={}
            if r.get('id')==job['id']:
                if not r.get('ok'):raise RuntimeError(r)
                while (server/'job.json').exists():time.sleep(.1)
                return
        if time.monotonic()-started>90:raise TimeoutError(f'Native job timed out: {job["id"]}')
        time.sleep(.2)
counter=0
def write_docx(bl,path):
    V.docx(bl,path);d=Document(path)
    for p in d.paragraphs:
        if p.runs and p.runs[0].font.size==Pt(12):p.paragraph_format.line_spacing=Pt(17.4)
    for t in d.tables[1:]:
        for row in t.rows:
            tr=row._tr.get_or_add_trPr()
            from docx.oxml import OxmlElement
            tr.append(OxmlElement('w:cantSplit'))
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.EXACTLY;p.paragraph_format.line_spacing=Pt(13.05)
    d.save(path)
def render(bl):
    global counter
    counter+=1;base=passes/f'pass_{counter:03d}';dx=base.with_suffix('.docx');raw=base.with_suffix('.raw.hwpx');hx=base.with_suffix('.hwpx');pdf=base.with_suffix('.pdf')
    write_docx(bl,dx);native(dx,[(raw,'HWPX')]);patch(raw,hx,[P.cap_of(b) for b in bl if b[0] in ('fig','table') and b[3]]);native(hx,[(pdf,'PDF')])
    print(json.dumps(dict(pass_number=counter,pages=len(fitz.open(pdf)),blocks=len(bl))),flush=True)
    return fitz.open(pdf)
P.render=render
if __name__=='__main__':
    blocks=R.blocks()
    if '--resume' in sys.argv:
        blocks=json.loads((TMP/'placement_state.json').read_text(encoding='utf-8'))
    blocks=[(*b[:3],True) if b[0]=='table' else b for b in blocks]
    # Save all reference measurements before source-derived staging.
    (TMP/'artifact.md').write_text(f'''Reference: {SOURCE}\nSHA256: {source_hash}\nOriginal preview: 8 pages; original native render: 8 pages.\nAuthority: D:/Assign/JIUJITSU/docs/template/졸업논문_양식.hwp, text extracted into template_full_text.txt.\nA4 210x297 mm, all margins20mm, header/footer0, no page numbers.\nTitle block 1x1 borderless full width, centred; title/name/chapter HFT 중고딕 bold12pt.\nTwo81mm columns separated8mm after the title, no later section switching.\nBody HFT 신명조9pt, spacing2%, native145%, first indent10pt, left/right0, justified.\nSection headings9pt; table/figure captions9pt, English, Fig. final period, Table without final period.\nReferences hanging30pt, no blank lines, Korean then English author order.\n7 data tables80mm, 6 inline figures<=79mm, no floating frames, column top/bottom placement.\nSource style/theme/media parts preserved in staging; prose slots, headings, title and relevant captions/table labels intentionally revised.\nHWPX/native PDF are authoritative final outputs because exact legacy HFT typography is not portable to Word.\n''',encoding='utf-8')
    if '--first' in sys.argv:
        doc=render(blocks);print(doc.name);doc.close();sys.exit(0)
    # Preserve source order and whole paragraphs. Put displaced objects at a
    # native column top rather than moving them past another numbered object.
    for iteration in range(14):
        doc=render(blocks);boxes,bad=P.badly_placed(doc,blocks);pages=len(doc);doc.close()
        (TMP/'placement_state.json').write_text(json.dumps(blocks,ensure_ascii=False),encoding='utf-8')
        assert len(boxes)==13,('Missing objects',len(boxes))
        print('placement',iteration,'pages',pages,'mid-column',len(bad),flush=True)
        if not bad:break
        progress=False
        for i,b in enumerate(blocks):
            if b[0] not in ('fig','table') or P.cap_of(b) not in bad or b[3]:continue
            if i and blocks[i-1][0] in ('fig','table') and (blocks[i-1][3] or P.cap_of(blocks[i-1]) in bad):continue
            blocks[i]=(*b[:3],True);progress=True
        if not progress:raise RuntimeError('A forced column-top object still appears between body paragraphs')
    else:raise RuntimeError('Column placement did not converge')
    doc=render(blocks);final_source=Path(doc.name);doc.close()
    base=final_source.with_suffix('')
    shutil.copy2(final_source,OUT/(R.NAME+'.pdf'));shutil.copy2(base.with_suffix('.hwpx'),OUT/(R.NAME+'.hwpx'))
    native(OUT/(R.NAME+'.hwpx'),[(OUT/(R.NAME+'.hwp'),'HWP')])
    (OUT/'layout_positions.json').write_text(json.dumps(dict(pages=pages,passes=counter,positions=boxes),ensure_ascii=False,indent=2),encoding='utf-8')
    (TMP/'final_blocks.json').write_text(json.dumps(blocks,ensure_ascii=False,indent=2),encoding='utf-8')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    print(json.dumps(dict(final=str(OUT),pages=pages,objects=len(boxes)),ensure_ascii=False))
