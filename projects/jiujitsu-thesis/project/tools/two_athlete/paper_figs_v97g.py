"""v97g (.venv): redraw paper figures 1-5 and 9 with corrected in-image TEXT only (same data, same code as v97f/v99):
  "홀드아웃 실전" -> "독립 실전" (body term), E2 title "관절 2,088개" -> "관절 2,808개" (the plotted data are the 38-group 2,808 joints),
  in-image figure numbers aligned with the paper (P1 -> 그림 1, E1 -> 그림 2, E2 -> 그림 3, E3 -> 그림 4, E4 -> 그림 5), "엉덩이" -> "고관절",
  and the long ViCoS tick label of figure 2 wrapped so it no longer overlaps. The flow chart's historical step text
  "(28그룹, 관절 2,088)" describes the first 174 frames and is kept.
Output: data/derived/two_athlete/paper_v97g/ (originals untouched)."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.text as mtext

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_figs_v97f as F

REPL = [('그림 P1.', '그림 1.'), ('그림 E1.', '그림 2.'), ('그림 E2.', '그림 3.'), ('그림 E3.', '그림 4.'), ('그림 E4.', '그림 5.'),
        ('관절 2,088개', '관절 2,808개'), ('홀드아웃 실전', '독립 실전'), ('엉덩이', '고관절'),
        ('ViCoS 실전 스파링\n복장 미기록', 'ViCoS 실전\n스파링\n복장 미기록')]
_orig = mtext.Text.set_text


def _set_text(self, s):
    if isinstance(s, str):
        for a, b in REPL: s = s.replace(a, b)
    return _orig(self, s)


def main():
    mtext.Text.set_text = _set_text
    F.EDA.COND = {k: v.replace('홀드아웃 실전', '독립 실전') for k, v in F.EDA.COND.items()}
    F.OUT = F.D/'paper_v97g'
    F.main()


if __name__ == '__main__':
    main()
