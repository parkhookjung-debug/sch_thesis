"""Compare numbers/citations of paper_draft_v98j.md (without the change-log appendix D) with paper_submission_v1.md; list what no longer appears."""
import collections
from pathlib import Path
import re

D = Path('D:/Assign/JIUJITSU/docs'); a = (D/'paper_draft_v98j.md').read_text(encoding='utf-8'); b = (D/'paper_submission_v1.md').read_text(encoding='utf-8')
c0 = a.index('## 부록 D.'); c1 = a.index('## 부록 E.'); a = a[:c0] + a[c1:]
tok = lambda s: collections.Counter(re.findall(r'\d+(?:[.,]\d+)*', re.sub(r'!\[[^\]]*\]\([^)]*\)|https?://\S+', '', s)))
na, nb = tok(a), tok(b)
print('tokens in v98j missing entirely from submission:', sorted(k for k in na if nb[k] == 0))
print('citations same:', set(re.findall(r'\[\d+\]', a)) == set(re.findall(r'\[\d+\]', b)), len(set(re.findall(r'\[\d+\]', b))))
print('figures', sorted(set(re.findall(r'^그림 \d+', b, re.M)), key=lambda x: int(x[3:])))
print('tables', re.findall(r'^표 ([0-9A-Z]+[a-z]?)\.', b, re.M))
print('image links same:', re.findall(r'!\[[^\]]*\]\(([^)]+)\)', a) == re.findall(r'!\[[^\]]*\]\(([^)]+)\)', b))
