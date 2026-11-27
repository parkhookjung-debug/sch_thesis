"""Keep native HWP geometry while preserving original scientific figure pixels."""
from pathlib import Path
import hashlib,json,os,shutil
import render_template_v7_20261114 as R
path=R.OUT/(R.R.NAME+'.pdf');backup=R.TMP/'native/final_native_pdf.pdf'
shutil.copy2(path,backup)
doc=R.fitz.open(path);oldtext=[p.get_text() for p in doc];boxes,_=R.P.badly_placed(doc,R.R.blocks());details=[]
for block in R.R.blocks():
    if block[0]!='fig':continue
    caption=R.P.cap_of(block);pi,col,y0,y1=boxes[caption];page=doc[pi];mid=page.rect.width/2
    imgs=[i for i in page.get_image_info(xrefs=True) if (i['bbox'][0]<mid)==(col==0)]
    info=min(imgs,key=lambda i:abs(i['bbox'][1]-y0));assert abs(info['bbox'][1]-y0)<2
    original=R.OUT/block[1]
    page.replace_image(info['xref'],filename=str(original))
    details.append(dict(caption=caption,page=pi+1,xref=info['xref'],original=str(original),native_size=[info['width'],info['height']]))
temp=path.with_name(path.stem+'_full_resolution.pdf');doc.save(temp,garbage=4,deflate=True);doc.close()
verified=R.fitz.open(temp);assert [p.get_text() for p in verified]==oldtext;verified.close();os.replace(temp,path)
(R.OUT/'figure_resolution.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
print('Restored original PNG resolution for',len(details),'figures; text and page geometry retained.')
