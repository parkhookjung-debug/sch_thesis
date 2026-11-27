"""docs/paper_submission_v1.md -> .docx (.venv-docs, python-docx): cover, contents field (updates when opened in Word), headings, lists, tables, figures."""
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

D = Path('D:/Assign/JIUJITSU/docs'); FONT = 'Malgun Gothic'
L = (D/'paper_submission_v1.md').read_text(encoding='utf-8').split('\n')
doc = Document(); sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2); sec.top_margin = sec.bottom_margin = Cm(2)
for name in ('Normal', 'Heading 1', 'Heading 2', 'List Bullet'):
    st = doc.styles[name]; st.font.name = FONT; st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), FONT)
doc.styles['Normal'].font.size = Pt(10); doc.styles['Heading 1'].font.size = Pt(13); doc.styles['Heading 2'].font.size = Pt(11)


def runs(p, text, size=None):
    text = text.replace('\\*', '*')
    for i, part in enumerate(re.split(r'\*\*', text)):
        for j, sub in enumerate(re.split(r'`', part)):
            if not sub: continue
            r = p.add_run(sub); r.bold = i % 2 == 1
            if size: r.font.size = Pt(size)


def center(text, size, bold=False, after=0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(text); r.font.size = Pt(size); r.bold = bold; p.paragraph_format.space_after = Pt(after)


def pagebreak():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def toc():
    doc.add_heading('목차', 1); p = doc.add_paragraph(); r = p.add_run()
    for kind, text in (('begin', None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ('separate', None), ('text', '목차는 Word에서 필드 업데이트(F9) 후 표시됩니다.'), ('end', None)):
        if kind == 'text': r.add_text(text); continue
        if kind: e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), kind)
        else: e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = text
        r._r.append(e)
    pagebreak()


title = re.search(r'c-title">(.*?)<', '\n'.join(L)).group(1)
center('졸업논문', 15, after=90); center(title, 18, True, 200); center('순천향대학교 AI빅데이터학과', 13); center('박상현', 13, after=12); center('지도교수 김재윤 교수', 12, after=30); center('2026년 12월', 12); pagebreak()
i = next(k for k, x in enumerate(L) if x.startswith('## 초록')); para = []


def flush():
    global para
    if para: runs(doc.add_paragraph(), ' '.join(para)); para = []


while i < len(L):
    x = L[i]
    if x.startswith('<!--TOC'): flush(); toc()
    elif x.startswith('## '):
        flush()
        if x[3:].startswith(('Abstract', '1. 서론', '참고문헌', '부록 A.')): pagebreak()
        doc.add_heading(x[3:], 1)
    elif x.startswith('### '): flush(); doc.add_heading(x[4:], 2)
    elif x.startswith('!['):
        flush(); m = re.match(r'!\[[^\]]*\]\(([^)]+)\)', x); doc.add_picture(str((D/m.group(1)).resolve()), width=Cm(16)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif x.startswith('|'):
        flush(); rows = []
        while i < len(L) and L[i].startswith('|'):
            if not re.match(r'^\|[\s:|-]+\|$', L[i]): rows.append([c.strip() for c in L[i].strip().strip('|').split('|')])
            i += 1
        i -= 1; n = max(len(r) for r in rows); t = doc.add_table(rows=len(rows), cols=n); t.style = 'Table Grid'
        for a, r in enumerate(rows):
            for b, c in enumerate(r):
                cell = t.cell(a, b); cell.text = ''; runs(cell.paragraphs[0], c, 8)
        doc.add_paragraph()
    elif re.match(r'^- ', x): flush(); runs(doc.add_paragraph(style='List Bullet'), x[2:])
    elif x.startswith('  ') and x.strip(): flush(); runs(doc.paragraphs[-1], ' ' + x.strip())
    elif not x.strip(): flush()
    else: para.append(x)
    i += 1
flush(); doc.save(D/'paper_submission_v1.docx'); print('docx ok', len(doc.tables), 'tables', len(doc.inline_shapes), 'figures')
