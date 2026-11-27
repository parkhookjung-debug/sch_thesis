"""Read-only PDF text/page inventory for manuscript review."""
import json
from pathlib import Path
import sys
from pypdf import PdfReader

sys.stdout.reconfigure(encoding='utf-8')

SOURCE=Path(r'D:\Assign\JIUJITSU\docs\paper_submission_v1.pdf')
OUT=Path(__file__).parent/'tmp/pdfs/submission_review_20261103'
OUT.mkdir(parents=True,exist_ok=True)
reader=PdfReader(SOURCE)
markers=['6.4 오류','6.9 표준','6.10 왜','8. 후속','부록 D.','표 5.','표 8.','표 12.','표 13.','표 7.','초록','Abstract']
pages=[]; text=[]
for i,p in enumerate(reader.pages,1):
    s=p.extract_text() or ''
    text.append(f'\n\n=== PDF PAGE {i} ===\n'+s)
    pages.append(dict(page=i,chars=len(s),markers=[m for m in markers if m in s],head=s[:140].replace('\n',' ')))
(OUT/'extracted.txt').write_text(''.join(text),encoding='utf-8')
(OUT/'page_inventory.json').write_text(json.dumps(pages,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(pages=len(pages),inventory=pages),ensure_ascii=False,indent=2))
