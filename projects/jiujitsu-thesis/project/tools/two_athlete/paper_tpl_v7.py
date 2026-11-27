"""v7 template paper (.venv-docs), built without opening 한글/한워드.
- No floating frames, no full-width bands, no section switching after the title: 13 figures/tables are inline, one column wide (<=80 mm),
  caption kept with its object (v6 floating frames overlapped body text in 한글).
- Line spacing is a fixed 13.05 pt (= 9 pt x 145 %, the template's '비율 145%'). Measured in 한글 on this PC: Word's "1.45 lines" imports as
  a 22 pt pitch with 함초롬바탕 (12-13 pages), "exactly 13.05 pt" as 13.0 pt. Table cells fixed 9.1 pt at 7 pt text.
- Rule 11 placement: Edge preview (same line pitch, same figure sizes) iterated with paper_tpl_v4_place until every figure/table sits at a
  column top or bottom. Content = docs/paper_template_v7.md (v6 content: v5 text, no DOI). Fonts 함초롬바탕/함초롬돋움.
Output: docs/paper_template_v7.docx, .pdf (preview), .html."""
from pathlib import Path
import shutil
import sys

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).parent))
import paper_tpl_v4_render as R
R.NAME = 'paper_template_v7'; R.MYEONG, R.GOTHIC = '함초롬바탕', '함초롬돋움'
R.CSS = (R.CSS.replace("'HY신명조', ", "").replace("'HY중고딕', 'Malgun Gothic'", "'HCR Dotum', 'Malgun Gothic'")
         .replace('figure img { width: 100%; }', 'figure img { width: 79mm; max-height: 115mm; object-fit: contain; }')
         .replace('.ref { text-indent: -30pt; padding-left: 30pt; font-size: 8.5pt;', '.ref { text-indent: -30pt; padding-left: 30pt; font-size: 9pt;'))
_pf, _runs = R.para_fmt, R.runs


def para_fmt(p, indent=True):
    _pf(p, indent); f = p.paragraph_format; f.line_spacing_rule = WD_LINE_SPACING.EXACTLY; f.line_spacing = Pt(13.05)


R.para_fmt = para_fmt
R.runs = lambda p, s, size=9, **k: _runs(p, s, 7 if size == 7.5 else size, **k)        # table text 7 pt like the preview
import paper_tpl_v6_hwp as V                                                            # inline Word writer (V.docx); 한글 is not used
import paper_tpl_v4_place as P
P.PDF, P.HTML = R.D/f'{R.NAME}.pdf', R.D/f'{R.NAME}.html'


def write_docx(bl):
    out = R.D/f'{R.NAME}.docx'; V.docx(bl, out); d = Document(out)
    for p in d.paragraphs:                                                              # chapter headings: 12 pt x 145 % like the preview
        if p.runs and p.runs[0].font.size == Pt(12): p.paragraph_format.line_spacing = Pt(17.4)
    for t in d.tables[1:]:                                                              # data tables (table 0 = title block)
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs: p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY; p.paragraph_format.line_spacing = Pt(9.1)
    d.save(out)


def main():
    bl, boxes, n = P.place(R.blocks()); write_docx(bl)
    final = P.render(bl); src = final.name; final.close(); shutil.copyfile(src, P.PDF)
    for c, (pi, col, y0, y1) in sorted(boxes.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])): print(f'{c[:9]:10s} page {pi + 1} col {"LR"[col]} y {y0:.0f}-{y1:.0f}')
    print('pages', n)


if __name__ == '__main__':
    main()
