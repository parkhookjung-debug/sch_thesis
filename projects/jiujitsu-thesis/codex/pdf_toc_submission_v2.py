"""Inventory heading pages and stamp page numbers using bundled PDF tools."""
import io
import json
from pathlib import Path
import re
import sys
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

sys.stdout.reconfigure(encoding='utf-8')
mode=sys.argv[1]
if mode=='pages':
    pdf,md=map(Path,sys.argv[2:4])
    hs=[m.group(2).strip() for m in re.finditer(r'^(##|###) (.+)$',md.read_text(encoding='utf-8'),re.M)]
    threshold=float(sys.argv[4]) if len(sys.argv)>4 else 14.0
    reader=PdfReader(pdf);pg=[]
    for page in reader.pages:
        chunks=[]
        def visit(s,cm,tm,font,size):
            # Chromium records CSS points in a 96-dpi text space (x 4/3).
            # 11-pt headings are 14.67; TOC/body stay <=13.34.
            if size>=threshold:chunks.append(s)
        page.extract_text(visitor_text=visit)
        pg.append(re.sub(r'\s','', ''.join(chunks)))
    pages={};start=0
    for title in hs:
        k=re.sub(r'\s','',title)
        for i in range(start,len(pg)):
            if k in pg[i]:pages[title]=i+1;start=i;break
    print(json.dumps(dict(count=len(pg),pages=pages,missing=[h for h in hs if h not in pages]),ensure_ascii=False))
elif mode=='stamp':
    source,target=map(Path,sys.argv[2:4]);reader=PdfReader(source);writer=PdfWriter()
    for i,page in enumerate(reader.pages,1):
        if i>1:
            buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=(float(page.mediabox.width),float(page.mediabox.height)))
            c.setFont('Helvetica',9);c.setFillColorRGB(.3,.3,.3)
            c.drawCentredString(float(page.mediabox.width)/2,22,str(i));c.save();buf.seek(0)
            page.merge_page(PdfReader(buf).pages[0])
        writer.add_page(page)
    writer.add_metadata({'/Title':'주짓수 하체 관절 위치와 선수 소유권 오류 평가','/Author':'박상현'})
    with target.open('wb') as f:writer.write(f)
    print(json.dumps(dict(pages=len(reader.pages),output=str(target)),ensure_ascii=False))
