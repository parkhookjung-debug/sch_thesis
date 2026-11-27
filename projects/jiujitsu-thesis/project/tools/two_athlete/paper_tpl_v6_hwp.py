"""v6 template paper (.venv-docs): Word file laid out and checked with Hancom 한글 itself (HWPFrame COM via hwp_pdf.ps1).
One two-column section after the title; figures/tables are inline objects one column wide (no column switching, no floating frames, which 한글
shifted or clipped in v5). Template rule 11: render with 한글, move any figure/table that has body text above and below it in its column to the
top of the next column (paragraph split there), repeat. Fonts: 함초롬바탕/함초롬돋움 - the template's 신명조/중고딕 (and HY versions) are not
installed here and 한글 falls back to 한컴바탕 (no Gothic title, long-dash hyphens).
Output: docs/paper_template_v7.hwp (saved by 한글), .docx, .pdf (= 한글 PDF)."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import time

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
import fitz

sys.path.insert(0, str(Path(__file__).parent))
import paper_tpl_v4_render as R
R.NAME = 'paper_template_v7'; R.MYEONG, R.GOTHIC = '함초롬바탕', '함초롬돋움'
import paper_tpl_v4_place as P

W = Path('D:/Assign/JIUJITSU/data/derived/two_athlete/paper_tpl_v7'); PS = Path(__file__).parent/'hwp_pdf.ps1'
_n = [0]


def docx(bl, path):
    doc = R.Document(); s0 = doc.sections[0]; R.setup(s0); R.cols(s0, 1)
    st = doc.styles['Normal']; st.font.name = R.MYEONG; st.font.size = Pt(9); st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), R.MYEONG)
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; R.no_borders(t); cell = t.cell(0, 0)
    for k, s in enumerate(b[1] for b in bl if b[0] == 'title'):
        p = cell.paragraphs[0] if k == 0 else cell.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Mm(8) if k == 2 else Pt(0); R.font(p.add_run(s), R.GOTHIC, 12, True)
    gap = doc.add_paragraph(); gap.paragraph_format.space_after = Mm(8); gap.paragraph_format.line_spacing = Pt(1)
    R.new_section(doc, 2)
    for b in bl:
        k = b[0]
        if k == 'h2':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True; R.font(p.add_run(b[1]), R.GOTHIC, 12, True)
        elif k == 'h3':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.keep_with_next = True; R.runs(p, b[1])
        elif k in ('p', 'pc'):
            p = doc.add_paragraph(); R.para_fmt(p, k == 'p'); R.runs(p, b[1])
        elif k == 'ref':
            p = doc.add_paragraph(); R.para_fmt(p, False); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.keep_together = True
            p.paragraph_format.left_indent = Pt(30); p.paragraph_format.first_line_indent = Pt(-30); R.runs(p, b[1], 9)
        elif k == 'fig':
            p = doc.add_paragraph(); R.single(p); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str((R.D/b[1]).resolve()), width=R.fig_width(R.D/b[1]))
            c = doc.add_paragraph(); R.para_fmt(c, False); c.paragraph_format.space_after = Pt(6); R.runs(c, b[2], 9)
        elif k == 'table':
            c = doc.add_paragraph(); R.para_fmt(c, False); c.paragraph_format.space_after = Pt(2); c.paragraph_format.keep_with_next = True; R.runs(c, b[1], 9)
            rows = b[2]; tt = doc.add_table(rows=len(rows), cols=len(rows[0])); tt.style = 'Table Grid'; tt.alignment = WD_TABLE_ALIGNMENT.CENTER
            ws = R.col_widths(rows); R.fixed(tt, ws)
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    x = tt.cell(i, j); x.width = Mm(ws[j]); x.text = ''; pp = x.paragraphs[0]; R.single(pp)
                    if i < len(rows) - 1: pp.paragraph_format.keep_with_next = True
                    R.runs(pp, v, 7.5, base_bold=(i == 0))
            sp = doc.add_paragraph(); R.single(sp); sp.paragraph_format.space_after = Pt(4)
    doc.save(path)


def render(bl):
    """write the Word file and let 한글 print it"""
    _n[0] += 1; W.mkdir(parents=True, exist_ok=True); dx = W/f'pass_{_n[0]:02d}.docx'; pdf = W/f'pass_{_n[0]:02d}.pdf'
    docx(bl, dx)
    if sum(b[0] in ('fig', 'table') for b in bl) == 13:   # resume point if 한글 stalls (not the probe render with one float lifted out)
        (W/'state.json').write_text(json.dumps(bl, ensure_ascii=False), encoding='utf-8')
    pdf.unlink(missing_ok=True); (W/'job.txt').write_text(f'{dx}|{pdf}', encoding='utf-8')
    t0 = time.time()
    while (W/'job.txt').exists():                          # the 한글 server deletes the job when done; first job may wait for the user's "모두 허용"
        if time.time() - t0 > 3600: raise SystemExit('한글 did not finish ' + dx.name)
        time.sleep(1)
    if not pdf.exists(): raise SystemExit('한글 PDF failed: ' + dx.name)
    return fitz.open(pdf)


def main():
    (W/'stop.txt').unlink(missing_ok=True); (W/'job.txt').unlink(missing_ok=True)
    srv = subprocess.Popen(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(PS.parent/'hwp_server.ps1'), '-Dir', str(W)])
    P.render = render                                      # placement loop now measures 한글's own layout
    st = W/'state.json'; bl = [tuple(b) for b in json.loads(st.read_text(encoding='utf-8'))] if st.exists() else R.blocks()
    _n[0] = max([int(f.stem[5:]) for f in W.glob('pass_*.docx')], default=0)
    try:
        bl, boxes, n = P.place(bl); last = W/f'pass_{_n[0]:02d}'
        hwp = R.D/f'{R.NAME}.hwp'; hwp.unlink(missing_ok=True); (W/'job.txt').write_text(f"{last.with_suffix('.docx')}|{hwp}", encoding='utf-8')
        while (W/'job.txt').exists(): time.sleep(1)       # 한글 saves the final layout as its own .hwp file
    finally: (W/'stop.txt').write_text('stop'); srv.wait(120)         # 한글 closes itself normally
    shutil.copyfile(last.with_suffix('.docx'), R.D/f'{R.NAME}.docx'); shutil.copyfile(last.with_suffix('.pdf'), R.D/f'{R.NAME}.pdf')
    for c, (pi, col, y0, y1) in sorted(boxes.items(), key=lambda kv: kv[1]): print(f'{c[:9]:10s} page {pi + 1} col {"LR"[col]} y {y0:.0f}-{y1:.0f}')
    print('pages', n, 'from', last.name)


if __name__ == '__main__':
    main()
