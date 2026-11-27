"""docs/paper_template_v2.md -> .docx (python-docx, template layout) and .pdf (HTML print preview with the installed fallback fonts) (.venv-docs).
Template: A4, margins 20 mm, header/footer 0, two columns 81 mm with 8 mm gap, body 9 pt Myeongjo, line spacing 145%, first-line indent 10 pt,
justified; title block = borderless 1x1 table across both columns, 8 mm below; chapter headings bold Gothic 12 pt; sections 9 pt Myeongjo;
references hanging indent 30 pt. Wide tables/figures (<!--wide-->) span both columns."""
import base64
from pathlib import Path
import re
import subprocess
import time

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

D = Path('D:/Assign/JIUJITSU/docs'); NAME = 'paper_template_v4'; EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
MYEONG, GOTHIC = 'HY신명조', 'HY중고딕'            # template fonts (Hangul maps them); PDF preview falls back to HCR Batang / Malgun Gothic


def blocks():
    L = (D/f'{NAME}.md').read_text(encoding='utf-8').split('\n'); out = []; i = 0; wide = False
    while i < len(L):
        x = L[i].rstrip()
        if not x: i += 1; continue
        if x == '<!--wide-->': wide = True; i += 1; continue
        if x.startswith('% '): out.append(('title', x[2:])); i += 1; continue
        if x.startswith('## '): out.append(('h2', x[3:])); i += 1; continue
        if x.startswith('### '): out.append(('h3', x[4:])); i += 1; continue
        if x.startswith('!['):
            path = re.search(r'\(([^)]+)\)', x).group(1); cap = L[i + 2].strip() if i + 2 < len(L) and L[i + 2].startswith('Fig.') else ''
            out.append(('fig', path, cap, wide)); wide = False; i += 3 if cap else 1; continue
        if x.startswith('Table ') and i + 2 < len(L) and L[i + 2].startswith('|'):
            j = i + 2; rows = []
            while j < len(L) and L[j].startswith('|'):
                if not re.match(r'^\|[\s:|-]+\|$', L[j]): rows.append([c.strip() for c in L[j].strip().strip('|').split('|')])
                j += 1
            out.append(('table', x, rows, wide)); wide = False; i = j; continue
        if x.startswith('<p class="ref">'): out.append(('ref', re.sub(r'</?p[^>]*>', '', x))); i += 1; continue
        out.append(('p', x)); i += 1
    return out


# ---------------- docx ----------------
def font(run, name, size, bold=False):
    run.font.name = name; run.font.size = Pt(size); run.bold = bold
    r = run._element.get_or_add_rPr(); f = r.get_or_add_rFonts(); f.set(qn('w:eastAsia'), name); f.set(qn('w:ascii'), name); f.set(qn('w:hAnsi'), name)


def spacing(run, val=2):                                   # 자간 2 (1/100 em -> twentieths of a point approx.)
    e = OxmlElement('w:spacing'); e.set(qn('w:val'), str(val)); rpr = run._element.get_or_add_rPr()
    after = [qn('w:' + t) for t in ('w', 'kern', 'position', 'sz', 'szCs', 'highlight', 'u', 'effect', 'bdr', 'shd', 'fitText', 'vertAlign', 'rtl', 'cs', 'em', 'lang', 'eastAsianLayout', 'specVanish', 'oMath')]
    nxt = next((c for c in rpr if c.tag in after), None)
    nxt.addprevious(e) if nxt is not None else rpr.append(e)        # schema order: spacing comes before sz


def runs(p, text, size=9, name=None, base_bold=False):
    for k, part in enumerate(re.split(r'\*\*', text)):
        if part:
            r = p.add_run(part); font(r, name or MYEONG, size, base_bold or k % 2 == 1)
            if size >= 9: spacing(r, 4)          # 자간 2% of 9 pt = 0.18 pt = 3.6 twentieths


def para_fmt(p, indent=True):
    f = p.paragraph_format; f.first_line_indent = Pt(10) if indent else Pt(0); f.left_indent = f.right_indent = Pt(0)
    f.space_before = f.space_after = Pt(0); f.line_spacing_rule = WD_LINE_SPACING.MULTIPLE; f.line_spacing = 1.45; p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def cols(section, n):
    sp = section._sectPr; c = sp.find(qn('w:cols'))
    if c is None: c = OxmlElement('w:cols'); sp.append(c)
    c.set(qn('w:num'), str(n)); c.set(qn('w:space'), str(int(8 / 25.4 * 1440)))


def new_section(doc, n):
    s = doc.add_section(WD_SECTION.CONTINUOUS); cols(s, n); setup(s); return s


def setup(s):
    s.page_width, s.page_height = Mm(210), Mm(297)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(20); s.header_distance = s.footer_distance = Mm(0)


def no_borders(t):
    tbl = t._tbl; pr = tbl.tblPr; b = OxmlElement('w:tblBorders')
    for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        x = OxmlElement(f'w:{e}'); x.set(qn('w:val'), 'nil'); b.append(x)
    pr.append(b)


COLW = 80.0                                                 # column 81 mm; tables and figures stay inside one column (no layout switch)


def single(p):
    f = p.paragraph_format; f.first_line_indent = Pt(0); f.left_indent = f.right_indent = Pt(0); f.space_before = f.space_after = Pt(0)
    f.line_spacing_rule = WD_LINE_SPACING.SINGLE


def fig_width(path, max_h=115.0):
    import fitz
    pm = fitz.Pixmap(str(path)); w, h = pm.width, pm.height; wd = min(79.0, max_h * w / h)
    return Mm(wd)


def col_widths(rows):
    """fixed column widths (mm) summing to COLW, proportional to the longest word/line in each column (min 9 mm)"""
    import math
    need = []
    for j in range(len(rows[0])):
        cells = [r[j] for r in rows]
        longest = max(len(c) for c in cells); word = max(len(w) for c in cells for w in c.split())
        need.append(max(9.0, min(36.0, 1.5 * max(word, math.sqrt(longest) * 3))))
    k = COLW / sum(need); return [round(x * k, 1) for x in need]


def fixed(t, ws):
    pr = t._tbl.tblPr
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); pr.append(lay)
    tw = pr.find(qn('w:tblW'))
    if tw is None: tw = OxmlElement('w:tblW'); pr.append(tw)
    tw.set(qn('w:w'), str(int(sum(ws) / 25.4 * 1440))); tw.set(qn('w:type'), 'dxa')
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn('w:gridCol')), ws): gc.set(qn('w:w'), str(int(w / 25.4 * 1440)))
    t.autofit = False


def docx(bl):
    doc = Document(); s0 = doc.sections[0]; setup(s0); cols(s0, 1)
    st = doc.styles['Normal']; st.font.name = MYEONG; st.font.size = Pt(9); st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), MYEONG)
    titles = [b[1] for b in bl if b[0] == 'title']
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; no_borders(t); cell = t.cell(0, 0); cell.paragraphs[0].text = ''
    for k, s in enumerate(titles):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Mm(8) if k == 2 else Pt(0); r = p.add_run(s); font(r, GOTHIC, 12, True)
    gap = doc.add_paragraph(); gap.paragraph_format.space_after = Mm(8); gap.paragraph_format.line_spacing = Pt(1)
    new_section(doc, 2); n2 = True
    for b in bl:
        kind = b[0]
        if kind == 'title': continue
        wide = kind in ('fig', 'table') and b[3]
        if wide and n2: new_section(doc, 1); n2 = False
        if not wide and not n2: new_section(doc, 2); n2 = True
        if kind == 'h2':
            p = doc.add_paragraph(); para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3)
            r = p.add_run(b[1]); font(r, GOTHIC, 12, True)
        elif kind == 'h3':
            p = doc.add_paragraph(); para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(5); runs(p, b[1])
        elif kind == 'p':
            p = doc.add_paragraph(); para_fmt(p); runs(p, b[1])
        elif kind == 'ref':
            p = doc.add_paragraph(); para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.keep_together = True; p.paragraph_format.left_indent = Pt(30); p.paragraph_format.first_line_indent = Pt(-30); runs(p, b[1], 8.5)
        elif kind == 'fig':
            p = doc.add_paragraph(); single(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(4); p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str((D/b[1]).resolve()), width=fig_width(D/b[1]))       # inline ("글자처럼 취급")
            c = doc.add_paragraph(); para_fmt(c, False); c.paragraph_format.space_after = Pt(6); runs(c, b[2], 9)
        elif kind == 'table':
            c = doc.add_paragraph(); para_fmt(c, False); c.paragraph_format.space_before = Pt(6); c.paragraph_format.space_after = Pt(2); c.paragraph_format.keep_with_next = True; runs(c, b[1], 9)
            rows = b[2]; tt = doc.add_table(rows=len(rows), cols=len(rows[0])); tt.style = 'Table Grid'; tt.alignment = WD_TABLE_ALIGNMENT.CENTER
            ws = col_widths(rows); fixed(tt, ws)
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    cl = tt.cell(i, j); cl.width = Mm(ws[j]); cl.text = ''; pp = cl.paragraphs[0]; single(pp)
                    if i < len(rows) - 1: pp.paragraph_format.keep_with_next = True
                    runs(pp, v, 7, base_bold=(i == 0))
            sp = doc.add_paragraph(); single(sp); sp.paragraph_format.space_after = Pt(4)
    doc.save(D/f'{NAME}.docx')


# ---------------- pdf preview ----------------
CSS = """
@page { size: A4; margin: 20mm; }
body { font-family: 'HY신명조', 'HCR Batang', 'Batang', serif; font-size: 9pt; line-height: 1.45; color: #000; margin: 0; letter-spacing: 0.02em; }
.title { width: 100%; text-align: center; margin: 0 0 8mm 0; }
.title div { font-family: 'HY중고딕', 'Malgun Gothic', sans-serif; font-weight: bold; font-size: 12pt; line-height: 1.5; word-break: keep-all; }
.title .gap { height: 8mm; }
.cols { column-count: 2; column-gap: 8mm; column-fill: auto; }
.cols { column-fill: balance; }
p { margin: 0; text-indent: 10pt; text-align: justify; }
h2 { font-family: 'HY중고딕', 'Malgun Gothic', sans-serif; font-size: 12pt; font-weight: bold; margin: 8pt 0 3pt 0; break-after: avoid; }
h3 { font-size: 9pt; font-weight: normal; margin: 5pt 0 0 0; break-after: avoid; }
.cap { text-indent: 0; font-size: 9pt; margin: 2pt 0 6pt 0; }
.tcap { text-indent: 0; font-size: 9pt; margin: 6pt 0 2pt 0; }
figure { margin: 4pt 0 0 0; text-align: center; break-inside: avoid; }
figure img { width: 100%; }
.wide { column-span: all; break-inside: avoid; margin: 4pt 0; }
.wide figure img { width: 165mm; }
.tb { break-inside: avoid; }
table { border-collapse: collapse; width: 100%; table-layout: auto; font-size: 7pt; line-height: 1.3; letter-spacing: 0; }
th, td { border: 0.6pt solid #444; padding: 1px 3px; vertical-align: top; text-align: left; }
th { font-weight: bold; }
.ref { text-indent: -30pt; padding-left: 30pt; font-size: 8.5pt; text-align: left; break-inside: avoid; }
"""


def esc(s):
    s = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    return re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)


def html(bl):
    t = [b[1] for b in bl if b[0] == 'title']
    out = ['<div class="title">' + ''.join((f'<div class="gap"></div>' if k == 2 else '') + f'<div>{esc(s)}</div>' for k, s in enumerate(t)) + '</div>', '<div class="cols">']
    for b in bl:
        k = b[0]
        if k == 'title': continue
        if k == 'h2': out.append(f'<h2>{esc(b[1])}</h2>')
        elif k == 'h3': out.append(f'<h3>{esc(b[1])}</h3>')
        elif k == 'p': out.append(f'<p>{esc(b[1])}</p>')
        elif k == 'ref': out.append(f'<p class="ref">{esc(b[1])}</p>')
        elif k == 'fig':
            img = base64.b64encode((D/b[1]).resolve().read_bytes()).decode()
            f = f'<figure><img src="data:image/png;base64,{img}"></figure><p class="cap">{esc(b[2])}</p>'
            out.append(f'<div class="wide">{f}</div>' if b[3] else f'<div class="tb">{f}</div>')
        elif k == 'table':
            rows = b[2]; h = '<tr>' + ''.join(f'<th>{esc(c)}</th>' for c in rows[0]) + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in r) + '</tr>' for r in rows[1:])
            f = f'<p class="tcap">{esc(b[1])}</p><table>{h}</table>'
            out.append(f'<div class="wide">{f}</div>' if b[3] else f'<div class="tb">{f}</div>')
    out.append('</div>')
    return f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>졸업논문</title><style>{CSS}</style></head><body>{"".join(out)}</body></html>'


def main():
    bl = blocks(); docx(bl)
    p = D/f'{NAME}.html'; p.write_text(html(bl), encoding='utf-8')
    subprocess.run([EDGE, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={D/(NAME + ".pdf")}', 'file:///' + str(p).replace('\\', '/')], capture_output=True, timeout=180)
    time.sleep(1); print('blocks', len(bl), 'tables', sum(b[0] == 'table' for b in bl), 'figures', sum(b[0] == 'fig' for b in bl), 'refs', sum(b[0] == 'ref' for b in bl))


if __name__ == '__main__':
    main()
