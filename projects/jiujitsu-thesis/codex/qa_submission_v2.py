from pathlib import Path
import json, sys
import pypdfium2 as pdfium
from PIL import Image,ImageDraw,ImageFont
from pypdf import PdfReader
ROOT=Path(__file__).parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'output/paper_submission_v2/paper_submission_v2.pdf'
out=ROOT/'tmp'/(source.stem+'_qa');out.mkdir(parents=True,exist_ok=True)
pdf=pdfium.PdfDocument(source)
font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',19)
thumbs=[]
for i,page in enumerate(pdf):
    im=page.render(scale=.65).to_pil().convert('RGB')
    canvas=Image.new('RGB',(410,600),'#dddddd');im.thumbnail((400,565))
    canvas.paste(im,((410-im.width)//2,28));ImageDraw.Draw(canvas).text((12,3),str(i+1),font=font,fill='black')
    thumbs.append(canvas)
    page.close()
for start in range(0,len(thumbs),12):
    sheet=Image.new('RGB',(410*4,600*3),'white')
    for j,im in enumerate(thumbs[start:start+12]):sheet.paste(im,((j%4)*410,(j//4)*600))
    sheet.save(out/f'contact_{start+1:02}.png')
r=PdfReader(source)
(out/'text.txt').write_text('\n\n'.join(f'===PAGE {i+1}===\n'+p.extract_text() for i,p in enumerate(r.pages)),encoding='utf-8')
print(json.dumps({'pages':len(pdf),'out':str(out)},ensure_ascii=False))
