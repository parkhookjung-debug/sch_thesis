"""v6 template paper, Word route (.venv-docs). No MS Word on this PC and 한글 export stalls on its file-access prompt, so placement uses the v4
method that does not depend on any one program's line breaking: figures/tables sit in borderless one-column floating frames anchored to the
column top (Word keeps them there however lines break), and the Edge preview PDF is iterated until all 13 sit at a column top/bottom (rule 11).
Content: docs/paper_template_v6.md (v4 text + v5 reference fixes, no DOI). Fonts: 함초롬바탕/함초롬돋움 (신명조/중고딕, HY versions not installed).
References 9 pt like the body (v5). Output: docs/paper_template_v6.docx, docs/paper_template_v6.pdf (preview), docs/paper_template_v6.html."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
import paper_tpl_v4_render as R
R.NAME = 'paper_template_v6'; R.MYEONG, R.GOTHIC = '함초롬바탕', '함초롬돋움'
R.CSS = R.CSS.replace("'HY신명조', ", "").replace("'HY중고딕', 'Malgun Gothic'", "'HCR Dotum', 'Malgun Gothic'")
_runs = R.runs
R.runs = lambda p, s, size=9, **k: _runs(p, s, 9 if size == 8.5 else size, **k)   # references at 9 pt (v4 used 8.5)
import paper_tpl_v4_place as P
P.PDF, P.HTML = R.D/f'{R.NAME}.pdf', R.D/f'{R.NAME}.html'

if __name__ == '__main__':
    P.main()
