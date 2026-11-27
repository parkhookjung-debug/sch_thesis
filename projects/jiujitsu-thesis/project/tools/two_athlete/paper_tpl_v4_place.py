"""Template rule 11 ("그림 또는 표는 본문의 위·아래에 배치한다") for the v4 template paper (.venv-docs).
1) PDF preview: render, find every figure/table that has body text both above and below it in its column, move it to the top of that column
   (the paragraph at the column top is split there), render again; repeat until all 13 sit at a column top or bottom.
2) Word file: every figure/table becomes a borderless 1x1 floating table anchored to the top of the column (vertAnchor=margin, tblpYSpec=top,
   no overlap), placed at the same text position, so it stays at the column top even where Hangul breaks lines differently."""
from pathlib import Path
import re
import subprocess
import sys
import time

import fitz
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

sys.path.insert(0, str(Path(__file__).parent))
import paper_tpl_v4_render as R

PDF = R.D/f'{R.NAME}.pdf'; HTML = R.D/f'{R.NAME}.html'
R.CSS += '\n.cont { text-indent: 0; }\n'
_html = R.html


def html(bl):                                            # continuation paragraphs (kind 'pc') have no first-line indent
    h = _html([('p', b[1]) if b[0] == 'pc' else b for b in bl]); marks = [b[0] == 'pc' for b in bl if b[0] in ('p', 'pc')]
    it = iter(marks)
    return re.sub(r'<p>', lambda m: '<p class="cont">' if next(it) else '<p>', h)


def render(bl):
    """print to a fresh file each pass (an open PDF cannot be overwritten on Windows)"""
    HTML.write_text(html(bl), encoding='utf-8'); _n[0] += 1
    out = R.D.parent/'data/derived/two_athlete/paper_tpl_v2/_place'/f'pass_{_n[0]:02d}.pdf'; out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([R.EDGE, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}', 'file:///' + str(HTML).replace('\\', '/')], capture_output=True, timeout=180)
    time.sleep(0.5); return fitz.open(out)


_n = [0]


cap_of = lambda b: b[2] if b[0] == 'fig' else b[1]
norm = lambda s: re.sub(r'\s|\*\*', '', s)


def float_boxes(doc, bl):
    """{caption: (page, col, y0, y1)} for every figure/table, from caption text, image rects and table rules"""
    out = {}
    for pi, pg in enumerate(doc):
        mid = pg.rect.width / 2; imgs = [fitz.Rect(i['bbox']) for i in pg.get_image_info()]; draws = [d['rect'] for d in pg.get_drawings()]
        for b in bl:
            if b[0] not in ('fig', 'table'): continue
            c = cap_of(b); hits = pg.search_for(c[:22])
            if not hits: continue
            r = hits[0]; col = 0 if r.x0 < mid else 1; same = lambda q: (q.x0 < mid) == (col == 0)
            if b[0] == 'fig':
                im = max((q for q in imgs if same(q) and q.y1 <= r.y0 + 2), key=lambda q: q.y1, default=None)
                y0 = im.y0 if im else r.y0; tail = [h for h in pg.search_for(c[-18:]) if same(h)]; y1 = max([r.y1] + [h.y1 for h in tail])
            else:
                y0 = r.y0; y1 = r.y1
                for q in sorted((q for q in draws if same(q) and q.y0 >= r.y0 - 1), key=lambda q: q.y0):
                    if q.y0 <= y1 + 6: y1 = max(y1, q.y1)
            out[c] = (pi, col, y0, y1)
    return out


def text_lines(pg, boxes, pi):
    mid = pg.rect.width / 2; fl = [(c, fitz.Rect(0 if col == 0 else mid, y0 - 1, mid if col == 0 else pg.rect.width, y1 + 1)) for c, (p, col, y0, y1) in boxes.items() if p == pi]
    lines = []
    for b in pg.get_text('dict')['blocks']:
        for ln in b.get('lines', []):
            r = fitz.Rect(ln['bbox']); t = ''.join(s['text'] for s in ln['spans']).strip()
            if t and not any(f.contains(r) or f.intersects(r) and r.height < 30 and f.y0 - 1 <= r.y0 <= f.y1 for _, f in fl): lines.append((r, t))
    return lines


def badly_placed(doc, bl):
    boxes = float_boxes(doc, bl); bad = []
    for c, (pi, col, y0, y1) in boxes.items():
        pg = doc[pi]; mid = pg.rect.width / 2
        L = [r for r, t in text_lines(pg, boxes, pi) if (r.x0 < mid) == (col == 0)]
        above = [r for r in L if r.y1 <= y0 + 1]; below = [r for r in L if r.y0 >= y1 - 1]
        if above and below: bad.append(c)
    return boxes, bad


def move_to_column_top(bl, c, doc, boxes):
    pi, col, _, _ = boxes[c]; i = next(k for k, b in enumerate(bl) if b[0] in ('fig', 'table') and cap_of(b) == c); fb = bl.pop(i)
    tp, tc = (pi, 1) if col == 0 else (pi + 1, 0)           # floats move forward: top of the next column
    doc = render(bl); bx = float_boxes(doc, bl)
    if tp >= len(doc): tp, tc = pi, col
    pg = doc[tp]; mid = pg.rect.width / 2
    L = sorted([(r, t) for r, t in text_lines(pg, bx, tp) if (r.x0 < mid) == (tc == 0)], key=lambda x: x[0].y0)
    cands = []
    for r, t in L[:12]:                                  # first body line at the column top (skip lines that belong to another float)
        top = norm(t)[:12]
        if len(top) < 6: continue
        cands = [k for k, b in enumerate(bl) if b[0] in ('p', 'pc', 'h2', 'h3', 'ref') and top in norm(b[1])]
        if cands: break
        fl = [k for k, b in enumerate(bl) if b[0] in ('fig', 'table') and (top in norm(cap_of(b)) or (b[0] == 'table' and any(top in norm(' '.join(rw)) for rw in b[2])))]
        if fl: bl.insert(fl[0] + 1, fb); return
    k = min(cands, key=lambda k: abs(k - i)); b = bl[k]; raw = b[1]
    n = norm(raw).index(top)
    if n == 0 or b[0] in ('h2', 'h3'):
        bl.insert(k, fb); return
    cnt = -1; cut = len(raw)                                 # map the normalised offset back to the raw text
    j = 0
    while j < len(raw):
        if raw.startswith('**', j): j += 2; continue
        if not raw[j].isspace():
            cnt += 1
            if cnt == n: cut = j; break
        j += 1
    a, z = raw[:cut].rstrip(), raw[cut:]
    if a.count('**') % 2: a += '**'; z = '**' + z
    bl[k:k + 1] = [(b[0], a), fb, ('pc', z)]


def place(bl):
    for it in range(30):
        doc = render(bl); boxes, bad = badly_placed(doc, bl)
        print('pass', it, 'pages', len(doc), 'mid-column', len(bad), [x[:9] for x in bad], flush=True)
        if not bad: return bl, boxes, len(doc)
        move_to_column_top(bl, bad[0], doc, boxes)
    raise SystemExit('placement did not converge')


# ---------------- Word file with floating figures/tables ----------------
def floating(t):
    pr = t._tbl.tblPr; p = OxmlElement('w:tblpPr')
    for k, v in dict(leftFromText='0', rightFromText='0', topFromText='0', bottomFromText=str(int(Mm(3).twips if hasattr(Mm(3), 'twips') else 170)),
                     vertAnchor='margin', horzAnchor='text', tblpXSpec='center', tblpYSpec='top').items(): p.set(qn('w:' + k), v)
    pr.insert(0, p); o = OxmlElement('w:tblOverlap'); o.set(qn('w:val'), 'never'); pr.append(o)


def docx(bl):
    doc = R.Document(); s0 = doc.sections[0]; R.setup(s0); R.cols(s0, 1)
    st = doc.styles['Normal']; st.font.name = R.MYEONG; st.font.size = Pt(9); st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), R.MYEONG)
    titles = [b[1] for b in bl if b[0] == 'title']
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; R.no_borders(t); cell = t.cell(0, 0)
    for k, s in enumerate(titles):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Mm(8) if k == 2 else Pt(0); r = p.add_run(s); R.font(r, R.GOTHIC, 12, True)
    gap = doc.add_paragraph(); gap.paragraph_format.space_after = Mm(8); gap.paragraph_format.line_spacing = Pt(1)
    R.new_section(doc, 2)
    for b in bl:
        kind = b[0]
        if kind == 'title': continue
        if kind == 'h2':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3)
            r = p.add_run(b[1]); R.font(r, R.GOTHIC, 12, True)
        elif kind == 'h3':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(5); R.runs(p, b[1])
        elif kind in ('p', 'pc'):
            p = doc.add_paragraph(); R.para_fmt(p, kind == 'p'); R.runs(p, b[1])
        elif kind == 'ref':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.keep_together = True
            p.paragraph_format.left_indent = Pt(30); p.paragraph_format.first_line_indent = Pt(-30); R.runs(p, b[1], 8.5)
        elif kind in ('fig', 'table'):
            ft = doc.add_table(rows=1, cols=1); R.no_borders(ft); R.fixed(ft, [80.0]); floating(ft); cl = ft.cell(0, 0); cl.width = Mm(80)
            if kind == 'fig':
                p = cl.paragraphs[0]; R.single(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str((R.D/b[1]).resolve()), width=R.fig_width(R.D/b[1]))
                c = cl.add_paragraph(); R.para_fmt(c, False); c.paragraph_format.space_before = Pt(2); R.runs(c, b[2], 9)
            else:
                c = cl.paragraphs[0]; R.para_fmt(c, False); c.paragraph_format.space_after = Pt(2); R.runs(c, b[1], 9)
                rows = b[2]; ws = R.col_widths(rows); ws = [w * 78 / sum(ws) for w in ws]
                tt = cl.add_table(rows=len(rows), cols=len(rows[0])); tt.style = 'Table Grid'; R.fixed(tt, ws)
                for i_, row in enumerate(rows):
                    for j_, v in enumerate(row):
                        x = tt.cell(i_, j_); x.width = Mm(ws[j_]); x.text = ''; pp = x.paragraphs[0]; R.single(pp); R.runs(pp, v, 7, base_bold=(i_ == 0))
                cl.add_paragraph().paragraph_format.space_after = Pt(0)
    doc.save(R.D/f'{R.NAME}.docx')


def main():
    bl = R.blocks(); bl, boxes, n = place(bl); docx(bl)
    final = render(bl); src = final.name; final.close()
    import shutil
    shutil.copyfile(src, PDF)
    pos = {c: ('top' if True else '') for c in boxes}
    for c, (pi, col, y0, y1) in sorted(boxes.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])):
        print(f'{c[:9]:10s} page {pi + 1} col {"LR"[col]} y {y0:.0f}-{y1:.0f}')
    print('pages', n)


if __name__ == '__main__':
    main()
