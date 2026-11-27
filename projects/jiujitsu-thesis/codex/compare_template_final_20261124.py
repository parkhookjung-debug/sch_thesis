from pathlib import Path
import zipfile,xml.etree.ElementTree as E,json,sys
import pypdfium2 as pdfium
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).parent/'tmp/template_final_review_20261124'
H='http://www.hancom.co.kr/hwpml/2011/head';P='http://www.hancom.co.kr/hwpml/2011/paragraph';C='http://www.hancom.co.kr/hwpml/2011/core'
def inspect(path,label):
 with zipfile.ZipFile(path) as z:
  h=E.fromstring(z.read('Contents/header.xml'));ss=[E.fromstring(z.read(n)) for n in z.namelist() if n.startswith('Contents/section') and n.endswith('.xml')]
 fonts={ff.get('lang'):{f.get('id'):f.get('face') for f in ff} for ff in h.iter(f'{{{H}}}fontface')}
 cp={c.get('id'):c for c in h.iter(f'{{{H}}}charPr')};pp={p.get('id'):p for p in h.iter(f'{{{H}}}paraPr')}
 def props(p):
  para=pp[p.get('paraPrIDRef')];out={'text':'','para':para.attrib,'align':[e.attrib for e in para.iter(f'{{{H}}}align')],'margin':[E.tostring(e,encoding='unicode') for e in para.iter(f'{{{H}}}margin')],'line':[e.attrib for e in para.iter(f'{{{H}}}lineSpacing')],'chars':[]}
  for r in p.findall(f'{{{P}}}run'):
   text=''.join(''.join(t.itertext()) for t in r.findall(f'{{{P}}}t'));out['text']+=text
   if not text.strip():continue
   c=cp[r.get('charPrIDRef')];f=c.find(f'{{{H}}}fontRef')
   out['chars'].append({'text':text[:45],'height':c.get('height'),'font':fonts['HANGUL'][f.get('hangul')],'ratio':c.find(f'{{{H}}}ratio').attrib,'spacing':c.find(f'{{{H}}}spacing').attrib,'bold':c.find(f'{{{H}}}bold') is not None})
  return out
 result={'pages':[],'cols':[],'paragraphs':[]}
 for s in ss:
  result['pages'] += [E.tostring(e,encoding='unicode') for e in s.iter(f'{{{P}}}pagePr')]
  result['cols'] += [e.attrib for e in s.iter(f'{{{P}}}colPr')]
  result['paragraphs'] += [props(p) for p in s.iter(f'{{{P}}}p')]
 result['paragraphs']=[p for p in result['paragraphs'] if p['text'].strip()]
 (root/(label+'_properties.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(label,'PAGES',result['pages'],'COLS',result['cols'])
 for p in result['paragraphs']:
  t=p['text']
  if label=='reference' and any(x in t for x in ['Ⅰ.','딥러닝을','저자 이름','본 졸업논문','(1) 논문의','사용글자','논문의 초록','논문은 대항목','중항목 제목','인용된 참고문헌','표와 그림','Table 1','Fig. 1']): print(json.dumps(p,ensure_ascii=False))
  if label=='current' and (len(t)>200 and len(t)<800 or t.startswith(('1. 서론','1. 논문','1.','2.1','Table 1','Fig. 1','박상현','PARK','Hinz'))): print(json.dumps(p,ensure_ascii=False)[:1800])
inspect(root/'reference.hwpx','reference')
inspect(Path('D:/Assign/JIUJITSU/docs/paper_template_v7_revised.hwpx'),'current')
for label,path in [('reference',root/'reference.pdf'),('current',Path('D:/Assign/JIUJITSU/docs/paper_template_v7_revised.pdf'))]:
 pdf=pdfium.PdfDocument(path);print(label,'PDF pages',len(pdf))
 pages=range(len(pdf)) if label=='reference' else [0,1,len(pdf)-2,len(pdf)-1]
 for n in pages:
  p=pdf[n];p.render(scale=1.5).to_pil().save(root/f'{label}-{n+1:02d}.png')
  (root/f'{label}-{n+1:02d}.txt').write_text(p.get_textpage().get_text_range(),encoding='utf-8')
