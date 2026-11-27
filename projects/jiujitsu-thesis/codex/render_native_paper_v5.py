import hashlib
import json
import sys
from pathlib import Path

import pypdfium2 as pdfium
from pypdf import PdfReader

base=Path('output/paper_template_v5')
source=base/(sys.argv[1] if len(sys.argv)>1 else 'native_v5.pdf')
suffix='_layout' if len(sys.argv)>1 else ''
if 'wide' in source.stem: suffix='_wide'
if 'flow' in source.stem: suffix='_flow'
if 'final' in source.stem: suffix='_final'
if 'final2' in source.stem: suffix='_final2'
dest=base/('native_pages'+suffix); dest.mkdir(exist_ok=True)
document=pdfium.PdfDocument(str(source))
for i in range(len(document)):
    page=document[i]
    bitmap=page.render(scale=2)
    bitmap.to_pil().save(dest/f'page-{i+1}.png')
    bitmap.close(); page.close()
reader=PdfReader(source)
texts=[p.extract_text() for p in reader.pages]
(base/('native_page_text'+suffix+'.txt')).write_text('\n\n'.join(f'PAGE {i+1}\n{t}' for i,t in enumerate(texts)),encoding='utf-8')
docx_source=base/('paper_template_v5'+suffix+'.docx')
receipt=dict(renderer='Hanword 2024 native DOCX PDF export',html_surrogate=False,
    source_docx=str(docx_source.resolve()),
    docx_sha256=hashlib.sha256(docx_source.read_bytes()).hexdigest(),
    pdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),pages=len(document),
    metadata={str(k):str(v) for k,v in reader.metadata.items()},
    nonempty_text_pages=sum(bool(t.strip()) for t in texts),visual_review_pending=True,
    canonical_renderer_unavailable='Bundled LibreOffice executable is unavailable')
(base/('native_render_receipt'+suffix+'.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
