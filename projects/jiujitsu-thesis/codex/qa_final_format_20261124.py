from pathlib import Path
import hashlib,json,sys,zipfile,xml.etree.ElementTree as E
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
from format_final_template_20261124 import OUT,TMP,NAME,H,P,C,q,txt
sys.path.insert(0,str(Path(__file__).parent/'tmp/v7_review_20261114/python_deps'))
import pymupdf as fitz
sys.stdout.reconfigure(encoding='utf-8')
def render():
 path=OUT/(NAME+'.pdf');doc=pdfium.PdfDocument(path);qa=TMP/'qa';qa.mkdir(exist_ok=True)
 before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in qa.glob('page-*.png')}
 for i,p in enumerate(doc):
  p.render(scale=1.6).to_pil().save(qa/f'page-{i+1:02d}.png')
  (qa/f'page-{i+1:02d}.txt').write_text(p.get_textpage().get_text_range(),encoding='utf-8')
 tiles=[]
 for i in range(len(doc)):
  im=Image.open(qa/f'page-{i+1:02d}.png').convert('RGB');im.thumbnail((298,422));tile=Image.new('RGB',(318,452),'#dddddd');tile.paste(im,((318-im.width)//2,20));ImageDraw.Draw(tile).text((10,433),str(i+1),fill='black');tiles.append(tile)
 for start in range(0,len(tiles),9):
  sheet=Image.new('RGB',(318*3,452*3),'white')
  for n,t in enumerate(tiles[start:start+9]):sheet.paste(t,((n%3)*318,(n//3)*452))
  sheet.save(qa/f'contact-{start//9+1}.png')
 changed=[i+1 for i in range(len(doc)) if before.get(f'page-{i+1:02d}.png')!=hashlib.sha256((qa/f'page-{i+1:02d}.png').read_bytes()).hexdigest()]
 fd=fitz.open(path);print(json.dumps({'pages':len(doc),'images':[(i+1,len(p.get_images())) for i,p in enumerate(fd) if p.get_images()],'changed_render_pages':changed},ensure_ascii=False))
 with zipfile.ZipFile(OUT/(NAME+'.hwpx')) as z:
  s=E.fromstring(z.read('Contents/section0.xml'));h=E.fromstring(z.read('Contents/header.xml'))
 (TMP/'native_section.xml').write_text(E.tostring(s,encoding='unicode'),encoding='utf-8')
 return len(doc)
if __name__=='__main__':render()
