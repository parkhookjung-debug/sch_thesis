from pathlib import Path
import json,re,sys,os
from format_final_template_20261124 import OUT,TMP,NAME,MD
sys.path.insert(0,str(Path(__file__).parent/'tmp/v7_review_20261114/python_deps'))
import pymupdf as fitz
sys.stdout.reconfigure(encoding='utf-8')
path=OUT/(NAME+'.pdf');doc=fitz.open(path);oldtext=[p.get_text() for p in doc]
assets=[MD.parent/p for p in re.findall(r'!\[\]\(([^)]+)\)',MD.read_text(encoding='utf-8'))]
images=[]
for pi,p in enumerate(doc):
 for info in p.get_image_info(xrefs=True):images.append((pi,0 if info['bbox'][0]<p.rect.width/2 else 1,info['bbox'][1],info))
images.sort(key=lambda i:i[:3]);assert len(images)==len(assets)==6
report=[]
for i,((pi,col,y,info),asset) in enumerate(zip(images,assets),1):
 doc[pi].replace_image(info['xref'],filename=str(asset))
 report.append({'figure':i,'page':pi+1,'bbox':list(info['bbox']),'source':str(asset),'native_pixels':[info['width'],info['height']]})
target=TMP/'full_resolution.pdf';doc.save(target,garbage=4,deflate=True);doc.close()
new=fitz.open(target);assert [p.get_text() for p in new]==oldtext;new.close();os.replace(target,path)
(TMP/'figures.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Restored six original-resolution figures; text and geometry unchanged')
