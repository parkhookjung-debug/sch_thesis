"""Reformat the reviewed HWPX against the user's final HWP template."""
from pathlib import Path
import copy,hashlib,io,json,re,zipfile,xml.etree.ElementTree as E
ROOT=Path(__file__).parent; TMP=ROOT/'tmp/template_final_edit_20261124'; OUT=ROOT/'output/paper_final_format_20261124'
SRC=Path('D:/Assign/JIUJITSU/docs/paper_template_v7_revised.hwpx')
REF=ROOT/'tmp/template_final_review_20261124/reference.hwpx'
MD=Path('D:/Assign/JIUJITSU/docs/paper_template_v7_revised.md')
NAME='졸업논문_최종양식_수정본'
H='http://www.hancom.co.kr/hwpml/2011/head';P='http://www.hancom.co.kr/hwpml/2011/paragraph';C='http://www.hancom.co.kr/hwpml/2011/core'
def q(ns,k):return '{'+ns+'}'+k
def txt(p):return ''.join(''.join(t.itertext()) for r in p.findall(q(P,'run')) for t in r.findall(q(P,'t')))
ABSTRACT='단일 카메라 주짓수 영상에서 고관절·무릎·발목의 위치 오류와 선수 소유권 오류를 평가하였다. 38그룹 234프레임에 두 선수의 하체 관절과 가림 유형을 주석하고 기성 포즈 추정 7개 모델을 비교하였다. 판정 가능한 1,764관절에서 주 파이프라인의 소유권·위치 정확도는 62.2%였으며, 가장 빈번한 오류는 상대 혼입이었다. 상대 가림에서 혼입 비율이 가장 높았으나 자기 가림과의 차이는 불확실하였다. 정답 기반 인스턴스 재선택은 혼입을 369건에서 100건으로 줄였지만 실사용 가능한 방법은 아니다. 관절 신뢰도만으로 혼입을 충분히 구분하지 못했고, 수정 OKS/AP와 소유권 지표의 모델 순위도 달랐다. 시작 마스크 보정은 모의 클릭을 사용한 개발 자료에서 개선되었으나 새 경기의 실제 사용자 시험에서는 확인되지 않았다. 결과는 소규모 탐색적 2D 평가이며, 두 선수의 하체 운동학 분석에는 위치 정확도와 별도로 관절 소유권 검증이 필요함을 시사한다.'
TMP.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)

def build():
 with zipfile.ZipFile(SRC) as z:parts={n:z.read(n) for n in z.namelist()}
 with zipfile.ZipFile(REF) as z:rh=E.fromstring(z.read('Contents/header.xml'));rs=E.fromstring(z.read('Contents/section0.xml'))
 for data in (parts['Contents/header.xml'],parts['Contents/section0.xml']):
  for _,(prefix,url) in E.iterparse(io.BytesIO(data),events=['start-ns']):
   try:E.register_namespace(prefix,url)
   except ValueError:pass
 h=E.fromstring(parts['Contents/header.xml']);s=E.fromstring(parts['Contents/section0.xml'])
 fonts={ff.get('lang'):ff for ff in h.iter(q(H,'fontface'))}
 def addfont(face):
  refs={}
  for lang,ff in fonts.items():
   f=next((f for f in ff if f.get('face')==face and f.get('type')=='HFT'),None)
   if f is None:
    f=copy.deepcopy(ff[-1]);f.set('id',str(max(int(x.get('id')) for x in ff)+1));f.set('face',face);f.set('type','HFT');ff.append(f);ff.set('fontCnt',str(len(ff)))
   refs[lang.lower()]=f.get('id')
  return refs
 fontids={role:addfont(face) for role,face in [('body','한양신명조'),('title','한양견명조'),('chapter','한양견고딕'),('section','한양중고딕')]}
 cps=h.find('.//'+q(H,'charProperties'));pps=h.find('.//'+q(H,'paraProperties'))
 chars={c.get('id'):c for c in cps};paras={p.get('id'):p for p in pps}
 bodyp=s[2];basecp=copy.deepcopy(chars[bodyp.find(q(P,'run')).get('charPrIDRef')]);basepp=copy.deepcopy(paras['39'])
 def newcp(role='body',size=10,bold=False,super=False,ratio=95):
  c=copy.deepcopy(basecp);c.set('id',str(max(int(c.get('id')) for c in cps)+1));c.set('height',str(int(size*100)));c.set('textColor','#000000')
  for tag in ('bold','italic','supscript','subscript'):
   for n in c.findall(q(H,tag)):c.remove(n)
  fr=c.find(q(H,'fontRef'))
  for k,v in fontids[role].items():fr.set(k,v)
  for tag,value in [('ratio',ratio),('spacing',0)]:
   for n in c.findall(q(H,tag)):
    for key in n.attrib:n.set(key,str(value))
  if bold:E.SubElement(c,q(H,'bold'))
  if super:E.SubElement(c,q(H,'supscript'))
  cps.append(c);chars[c.get('id')]=c;return c.get('id')
 def newpp(align='JUSTIFY',line=140,indent=2000,left=0,right=0,before=0,after=0,keep=False,keep_lines=False):
  p=copy.deepcopy(basepp);p.set('id',str(max(int(p.get('id')) for p in pps)+1));p.set('snapToGrid','0')
  p.find(q(H,'align')).set('horizontal',align)
  br=p.find(q(H,'breakSetting'));br.set('keepWithNext','1' if keep else '0');br.set('keepLines','1' if keep_lines else '0');br.set('widowOrphan','1')
  for m in p.iter(q(H,'margin')):
   # The default branch doubles horizontal units in the native HWPX format.
   par=next(n for n in p.iter() if m in list(n));factor=2 if par.tag==q(P,'default') else 1
   for key,val in [('intent',indent),('left',left),('right',right),('prev',before),('next',after)]:m.find(q(C,key)).set('value',str(val*factor if key in ('intent','left','right') else val))
  for n in p.iter(q(H,'lineSpacing')):n.set('type','PERCENT');n.set('value',str(line));n.set('unit','HWPUNIT')
  pps.append(p);paras[p.get('id')]=p;return p.get('id')
 cbody=newcp();cbold=newcp(bold=True);csuper=newcp(super=True);ctitle=newcp('title',16,ratio=100);cengtitle=newcp('title',16);cauthor=newcp('section',11,ratio=100)
 cchapter=newcp('chapter',13,ratio=100);csection=newcp('section',11);ccaption=newcp(size=9);ctable=newcp(size=9);ctablebold=newcp(size=9,bold=True);cheader=newcp(size=9);csmall=newcp(size=1)
 cabstracthead=newcp('section',12,bold=True)
 pbody=newpp();pchapter=newpp('CENTER',indent=0,before=1400,after=1400,keep=True,keep_lines=True);psection=newpp('LEFT',indent=0,before=1400,after=1400,keep=True,keep_lines=True)
 pcaption=newpp(line=110,indent=0,after=500,keep_lines=True);ptablecap=newpp(line=110,indent=0,after=400,keep=True,keep_lines=True)
 ptableleft=newpp('LEFT',indent=0);ptablecenter=newpp('CENTER',indent=0);pref=newpp(indent=-2000,keep_lines=True);panchor=newpp(line=100,indent=0)
 ptitle=newpp('CENTER',line=160,indent=0,after=1000,keep=True,keep_lines=True);pauthor=newpp('CENTER',indent=0,after=600,keep=True,keep_lines=True);paffil=newpp('CENTER',indent=0,after=1000,keep=True,keep_lines=True)
 pjournal=newpp('LEFT',indent=0,after=1800,keep=True);pabshead=newpp('CENTER',indent=0,before=600,after=600,keep=True);pabstract=newpp(line=130,indent=2000,left=2126,right=2126,after=1200)
 pheader=newpp('RIGHT',line=100,indent=0);pheaderline=newpp('LEFT',line=100,indent=0)
 def run(t,c):
  r=E.Element(q(P,'run'),charPrIDRef=c);n=E.SubElement(r,q(P,'t'));lines=t.split('\n');n.text=lines[0]
  for line in lines[1:]:E.SubElement(n,q(P,'lineBreak')).tail=line
  return r
 def para(t,c,pr):
  p=E.Element(q(P,'p'),id='0',paraPrIDRef=pr,styleIDRef='0',pageBreak='0',columnBreak='0',merged='0');p.append(run(t,c));return p
 # Keep the source package, scientific figures and data tables intact.
 first=s[0];title_table=next(first.iter(q(P,'tbl')));sub=title_table.find('.//'+q(P,'subList'));oldtitle=[txt(p) for p in sub.findall(q(P,'p'))]
 for n in list(sub):sub.remove(n)
 fields=[('순천향대학교 AI빅데이터학과 졸업논문집',cheader,pjournal),(oldtitle[0].replace(': ',':\n'),ctitle,ptitle),('박상현',cauthor,pauthor),('순천향대학교 AI빅데이터학과',cbody,paffil),(oldtitle[1].replace(': ',':\n'),cengtitle,ptitle),('PARK, Sang-Hyun',cauthor,pauthor),('Department of AI and Big Data, Soonchunhyang University',cbody,paffil),('Abstract',cabstracthead,pabshead),(ABSTRACT,cbody,pabstract)]
 for t,c,p in fields:sub.append(para(t,c,p))
 title_table.set('pageBreak','NONE');title_table.find(q(P,'sz')).set('width','49608');title_table.find(q(P,'sz')).set('height','0')
 title_table.find(q(P,'pos')).set('horzAlign','LEFT');title_table.find(q(P,'outMargin')).set('bottom','1700')
 for n in title_table.iter(q(P,'cellSz')):n.set('width','49608');n.set('height','0')
 for n in title_table.iter(q(P,'cellMargin')):
  for k in n.attrib:n.set(k,'0')
 for n in title_table.findall(q(P,'inMargin')):
  for k in n.attrib:n.set(k,'0')
 sub.set('vertAlign','TOP')
 sec=next(s.iter(q(P,'secPr')));refpage=copy.deepcopy(next(rs.iter(q(P,'pagePr'))));oldpage=sec.find(q(P,'pagePr'));sec.insert(list(sec).index(oldpage),refpage);sec.remove(oldpage)
 sec.find(q(P,'visibility')).set('hideFirstHeader','1');sec.find(q(P,'visibility')).set('hideFirstPageNum','0')
 for col in s.iter(q(P,'colPr')):
  if col.get('colCount')=='2':col.set('sameGap','1700')
 # Reuse the native template's running-header rule; omit its old year/volume placeholders.
 ctrl=E.SubElement(first.find(q(P,'run')),q(P,'ctrl'))
 header=E.SubElement(ctrl,q(P,'header'),id='82001',applyPageType='BOTH')
 sl=E.SubElement(header,q(P,'subList'),id='',textDirection='HORIZONTAL',lineWrap='BREAK',vertAlign='TOP',linkListIDRef='0',linkListNextIDRef='0',textWidth='49608',textHeight='4252',hasTextRef='0',hasNumRef='0')
 sl.append(para('박상현 : 주짓수 영상의 하체 관절 위치 및 소유권 오류',cheader,pheader))
 rp=para('',cheader,pheaderline);rect=copy.deepcopy(next(n for n in rs.iter(q(P,'rect')) if n.find(q(P,'sz')).get('height')=='85'));rect.set('id','82002');rect.set('instid','82002');rp[0].insert(0,rect);sl.append(rp)
 ctrl.append(copy.deepcopy(next(rs.iter(q(P,'pageNum')))))
 # Resolve every reference by author/year, then number first appearances.
 md=MD.read_text(encoding='utf-8');reftexts=re.findall(r'<p class="ref">(.*?)</p>',md)
 refmap={}
 for t in reftexts:
  m=re.match(r'(.+?)\s*\((\d{4})\)\s*(.*)',t);assert m,t
  authors,year,rest=m.groups();firstauthor=authors.split(';')[0].split(',')[0].strip();refmap[(firstauthor,year)]=(authors,rest,t)
 order=[];numbers={};citation_log=[]
 def key_for(t):
  year=re.search(r'\b((?:19|20)\d{2})\b',t).group(1)
  matches=[k for k in refmap if k[1]==year and t.strip().startswith(k[0])]
  assert len(matches)==1,(t,matches);return matches[0]
 def cite(keys):
  ns=[]
  for key in keys:
   if key not in numbers:numbers[key]=len(numbers)+1;order.append(key)
   ns.append(numbers[key])
  ns=sorted(set(ns));return ', '.join(map(str,ns))+')'
 def replacements(text):
  result=[]
  for m in re.finditer(r'\(([^()]*(?:19|20)\d{2}[^()]*)\)',text):
   inside=m.group(1)
   if re.fullmatch(r'\d{4}',inside):
    if text[:m.start()].endswith('Ronchi와 Perona'):keys=[('Ronchi',inside)]
    elif text[:m.start()].endswith('Hudovernik와 Skočaj'):keys=[('Hudovernik',inside)]
    else:continue
   else:
    chunks=inside.split(';')
    if not all(re.search(r'\b(?:19|20)\d{2}\b',c) for c in chunks):continue
    try:keys=[key_for(c) for c in chunks]
    except (AssertionError,AttributeError):continue
   new=cite(keys);result.append((m.start(),m.end(),new));citation_log.append({'old':m.group(),'new':new,'references':[list(k) for k in keys]})
  return result
 def rewrite(p,reps):
  if not reps:return
  segments=[];at=0;controls=[]
  for r in p.findall(q(P,'run')):
   for child in r:
    if child.tag!=q(P,'t'):controls.append((r.get('charPrIDRef'),copy.deepcopy(child)))
   text=''.join(''.join(n.itertext()) for n in r.findall(q(P,'t')))
   segments.append((at,at+len(text),text,r.get('charPrIDRef')));at+=len(text)
  source=txt(p)
  for r in list(p.findall(q(P,'run'))):p.remove(r)
  for cp,n in controls:
   rr=E.SubElement(p,q(P,'run'),charPrIDRef=cp);rr.append(n)
  def emit(a,b):
   for start,end,t,cp in segments:
    lo,hi=max(a,start),min(b,end)
    if hi>lo:p.append(run(source[lo:hi],cp))
  cursor=0
  for a,b,t in reps:emit(cursor,a);p.append(run(t,csuper));cursor=b
  emit(cursor,len(source))
 originalbody=list(s)[1:];refs=[];data_tables=[];roman=['Ⅰ','Ⅱ','Ⅲ','Ⅳ','Ⅴ','Ⅵ']
 for p in originalbody:
  text=txt(p);p.set('columnBreak','0');p.set('pageBreak','0')
  if text in reftexts:refs.append(p);s.remove(p);continue
  if text=='7. 참고문헌':
   for n in list(p.findall(q(P,'run'))):p.remove(n)
   p.append(run('참고문헌',cchapter));p.set('paraPrIDRef',pchapter);continue
  # Adapt run typography while retaining meaningful emphasis.
  for r in p.findall(q(P,'run')):
   c=chars[r.get('charPrIDRef')];r.set('charPrIDRef',cbold if c.find(q(H,'bold')) is not None else cbody)
  if re.match(r'^[1-6]\. ',text):
   chapter=int(text.split('.')[0]);new=roman[chapter-1]+'. '+text.split('. ',1)[1]
   if chapter==2:new='Ⅱ. 관련 연구'
   for r in list(p.findall(q(P,'run'))):
    if not list(r.findall(q(P,'ctrl'))):p.remove(r)
   p.append(run(new,cchapter));p.set('paraPrIDRef',pchapter)
  elif re.match(r'^\d\.\d ',text):
   new=re.sub(r'^\d\.(\d) ',r'\1. ',text)
   for r in list(p.findall(q(P,'run'))):p.remove(r)
   p.append(run(new,csection));p.set('paraPrIDRef',psection)
  elif re.match(r'^(?:Table \d+\.|Fig\. \d+\.) ',text):
   p.set('paraPrIDRef',ptablecap if text.startswith('Table ') else pcaption)
   for r in p.findall(q(P,'run')):r.set('charPrIDRef',ccaption)
  elif not text:
   p.set('paraPrIDRef',panchor)
   for r in p.findall(q(P,'run')):r.set('charPrIDRef',csmall)
  else:
   p.set('paraPrIDRef',pbody)
   # Remove the advisor attribution, without creating a new ethics assertion.
   if '지도교수 확인 결과 별도 연구윤리 심의 대상이 아니다.' in text:
    a=text.index('지도교수 확인 결과');b=a+len('지도교수 확인 결과 별도 연구윤리 심의 대상이 아니다. ')
    rewrite(p,[(a,b,'')]);text=txt(p)
    # rewrite uses a superscript role for replacements; the empty run is harmless.
   rewrite(p,replacements(text))
  for table in p.iter(q(P,'tbl')):
   data_tables.append(table);table.set('pageBreak','NONE')
   table.find(q(P,'pos')).set('treatAsChar','1');table.find(q(P,'pos')).set('affectLSpacing','1')
   oldwidth=int(table.find(q(P,'sz')).get('width'));table.find(q(P,'sz')).set('width','23954')
   for n in table.findall(q(P,'inMargin')):
    for k in n.attrib:n.set(k,'100')
   for cell in table.iter(q(P,'tc')):
    cell.set('hasMargin','1')
    cm=cell.find(q(P,'cellMargin'))
    if cm is not None:
     for k in cm.attrib:cm.set(k,'100')
    sz=cell.find(q(P,'cellSz'));sz.set('width',str(round(int(sz.get('width'))*23954/oldwidth)))
    for pp in cell.iter(q(P,'p')):
     old=paras.get(pp.get('paraPrIDRef'));al=old.find(q(H,'align')).get('horizontal') if old is not None else 'LEFT'
     if re.fullmatch(r'[\d.,%()°−+–\s-]+',txt(pp)):al='CENTER'
     pp.set('paraPrIDRef',ptablecenter if al=='CENTER' else ptableleft)
     for rr in pp.findall(q(P,'run')):
      oldc=chars[rr.get('charPrIDRef')];rr.set('charPrIDRef',ctablebold if oldc.find(q(H,'bold')) is not None else ctable)
 assert len(refs)==41 and len(data_tables)==7
 assert len(order)==41,('Uncited references',set(refmap)-set(order))
 def bibliography(key):
  authors,rest,_=refmap[key];year=key[1];aa=authors.split('; ')
  authors=' & '.join([', '.join(aa[:-1]),aa[-1]]) if len(aa)>1 else aa[0]
  rest=rest.rstrip('.')
  if key[0] in ('COCO API','Jocher'):
   title,url=rest.split(', https://',1)
   return f'{numbers[key]}) {authors} : {title.strip(chr(34))}, {year}, https://{url}.'
  rest=re.sub(r', (\d+(?:\([^)]*\))?), ((?:e|Art\. )?\d+(?:[-–]\d+)?)$',r' \1 : \2',rest)
  rest=re.sub(r', (\d+[-–]\d+)$',r' : \1',rest)
  return f'{numbers[key]}) {authors} : {rest}, {year}.'
 for key in order:
  refp=para(bibliography(key),cbody,pref)
  if key[0]=='COCO API':
   urlpp=newpp(indent=-2000,keep_lines=True);paras[urlpp].find(q(H,'breakSetting')).set('breakLatinWord','BREAK_WORD');refp.set('paraPrIDRef',urlpp)
  s.append(refp)
 # Keep figure and caption together through native paragraph pagination.
 children=list(s)
 for i,p in enumerate(children[:-1]):
  if list(p.iter(q(P,'pic'))):p.set('paraPrIDRef',newpp(line=100,indent=0,keep=True,keep_lines=True))
 for pp in pps:
  # Clear default forced page breaks inherited from Word.
  br=pp.find(q(H,'breakSetting'))
  if br is not None:br.set('pageBreakBefore','0')
 for parent in s.iter():
  for child in list(parent):
   if child.tag==q(P,'linesegarray'):parent.remove(child)
 cps.set('itemCnt',str(len(cps)));pps.set('itemCnt',str(len(pps)))
 parts['Contents/header.xml']=E.tostring(h,encoding='utf-8',xml_declaration=True)
 parts['Contents/section0.xml']=E.tostring(s,encoding='utf-8',xml_declaration=True)
 # Source preview is stale after reformatting; native Hancom recreates it.
 parts['Preview/PrvText.txt']='\r\n'.join(txt(p) for p in s).encode('utf-8')
 target=TMP/'formatted.hwpx'
 with zipfile.ZipFile(target,'w') as z:
  for n,b in parts.items():z.writestr(n,b,compress_type=zipfile.ZIP_STORED if n=='mimetype' else zipfile.ZIP_DEFLATED)
 (TMP/'citation_map.json').write_text(json.dumps({'order':[{'number':numbers[k],'key':list(k),'formatted':bibliography(k)} for k in order],'occurrences':citation_log},ensure_ascii=False,indent=2),encoding='utf-8')
 (TMP/'roles.json').write_text(json.dumps({'chars':{'body':cbody,'body_bold':cbold,'citation':csuper,'title':ctitle,'author':cauthor,'chapter':cchapter,'section':csection,'caption':ccaption},'paras':{'body':pbody,'chapter':pchapter,'section':psection,'reference':pref,'abstract':pabstract}},indent=2),encoding='utf-8')
 artifact=f'''Reference: C:/Users/parkh/Downloads/졸업논문양식_최종.hwp\nReference SHA256: {hashlib.sha256(Path('C:/Users/parkh/Downloads/졸업논문양식_최종.hwp').read_bytes()).hexdigest()}\nReference native render: 3 pages, inspected all 3.\nSource reviewed HWPX: {SRC}\nPage: A4 59528x84188 HWP units; top/bottom5668, left/right4960, header/footer4252, gutter0. Two columns with1700 gap.\nBody: HFT 한양신명조10pt, ratio95, spacing0, native140%, first indent2characters, justified.\nChapter: HFT 한양견고딕13pt, centered, Roman numerals, one line before/after. Section: HFT 한양중고딕11pt, left, local Arabic numbering, one line before/after.\nFront matter: native borderless source table, full175mm; Korean/English titles16pt견명조, authors11pt중고딕, affiliation10pt신명조. Korean affiliation exactly 순천향대학교 AI빅데이터학과; English translation from supplied template. No addresses/advisor (explicit user override). Abstract10pt신명조,130%, page-total25mm lateral margins.\nFigures6, data tables7, source7table data+6PNG binaries preserve-only; captions English9pt신명조110%. Tables9pt신명조140%.\nReferences41, numbered by first citation, superscript n), hanging20pt,140%, justified. Preserve author names/titles/publication metadata.\nRunning header shortened author/title, native source rule; first page journal label, page numbers bottom-center. No source placeholder volume/year.\nNative HWP/HWPX/PDF authoritative. Research results unchanged. All final pages require visual inspection.\n'''
 (TMP/'artifact.md').write_text(artifact,encoding='utf-8')
 return target
if __name__=='__main__':print(build())
