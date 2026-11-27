"""Every number in the template-format text (body, tables, captions; not the reference list) must already appear in the v1 submission text."""
from pathlib import Path
import re

D = Path('D:/Assign/JIUJITSU/docs')
v1 = (D/'paper_submission_v1.md').read_text(encoding='utf-8'); t = (D/'paper_template_v4.md').read_text(encoding='utf-8')
t = t[:t.index('## 7. 참고문헌')]
t = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', t); t = re.sub(r'\([^()]*\d{4}[a-z]?\)', '', t); t = re.sub(r'\(\d{4}[a-z]?\)', '', t)   # citations
num = lambda s: set(re.findall(r'\d+(?:[.,]\d+)*', s))
print('numbers not in v1:', sorted(num(t) - num(v1), key=lambda x: float(x.replace(',', ''))))
