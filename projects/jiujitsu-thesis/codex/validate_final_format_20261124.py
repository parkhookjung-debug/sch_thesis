from pathlib import Path
import hashlib,json,re,zipfile,xml.etree.ElementTree as E,sys
from format_final_template_20261124 import OUT,TMP,NAME,SRC,MD,H,P,C,q,txt,ABSTRACT
sys.stdout.reconfigure(encoding='utf-8')
def load(path):
 with zipfile.ZipFile(path) as z:return E.fromstring(z.read('Contents/header.xml')),E.fromstring(z.read('Contents/section0.xml')),{n:z.read(n) for n in z.namelist() if n.startswith('BinData/')}
h,s,bins=load(OUT/(NAME+'.hwpx'));oh,old,oldbins=load(SRC)
cps={c.get('id'):c for c in h.iter(q(H,'charPr'))};pps={p.get('id'):p for p in h.iter(q(H,'paraPr'))}
fonts={ff.get('lang'):{f.get('id'):(f.get('face'),f.get('type')) for f in ff} for ff in h.iter(q(H,'fontface'))}
report=[]
def check(item,ok,detail=None):
 report.append({'item':item,'passed':bool(ok),'detail':detail});assert ok,(item,detail)
def pp(p):return pps[p.get('paraPrIDRef')]
def cp(r):return cps[r.get('charPrIDRef')]
def chars(p):return [cp(r) for r in p.findall(q(P,'run')) if ''.join(''.join(t.itertext()) for t in r.findall(q(P,'t'))).strip()]
def font(c):return fonts['HANGUL'][c.find(q(H,'fontRef')).get('hangul')]
def margin(p,key):return int(pp(p).find('.//'+q(H,'margin')).find(q(C,key)).get('value'))
def line(p,n):return all(x.get('type')=='PERCENT' and x.get('value')==str(n) for x in pp(p).iter(q(H,'lineSpacing')))
def typography(p,face,size,ratio=95):return bool(chars(p)) and all(font(c)==(face,'HFT') and c.get('height')==str(size*100) and all(x==str(ratio) for x in c.find(q(H,'ratio')).attrib.values()) and all(x=='0' for x in c.find(q(H,'spacing')).attrib.values()) for c in chars(p))
page=next(s.iter(q(P,'pagePr')));mar=page.find(q(P,'margin'))
check('A4 and new template margins',page.get('width')=='59528' and page.get('height')=='84188' and mar.attrib=={'header':'4252','footer':'4252','gutter':'0','left':'4960','right':'4960','top':'5668','bottom':'5668'},mar.attrib)
check('Two columns and 6mm gap',any(c.get('colCount')=='2' and c.get('sameGap')=='1700' for c in s.iter(q(P,'colPr'))))
alltext='\n'.join(txt(p) for p in s.iter(q(P,'p')))
check('Affiliation and explicit omissions','순천향대학교 AI빅데이터학과' in alltext and 'Department of AI and Big Data, Soonchunhyang University' in alltext and not any(x in alltext for x in ('지도교수','순천향로','Soonchunhyangro','충남 아산시')))
absps=[p for p in s.iter(q(P,'p')) if txt(p)==ABSTRACT]
check('Abstract 10pt 130% and 25mm page-total margins',len(absps)==1 and typography(absps[0],'한양신명조',10) and line(absps[0],130) and margin(absps[0],'left')==margin(absps[0],'right')==2126)
chapters=[p for p in s if re.match(r'^[ⅠⅡⅢⅣⅤⅥ]\. ',txt(p))];sections=[p for p in s if re.match(r'^\d\. ',txt(p))]
check('Six Roman chapters 13pt centered',len(chapters)==6 and all(typography(p,'한양견고딕',13,100) and pp(p).find(q(H,'align')).get('horizontal')=='CENTER' and margin(p,'prev')==margin(p,'next')==1400 for p in chapters))
check('Section headings 11pt local Arabic numbering',len(sections)==19 and all(typography(p,'한양중고딕',11) and pp(p).find(q(H,'align')).get('horizontal')=='LEFT' for p in sections),len(sections))
captions=[p for p in s if re.match(r'^(?:Table \d+\.|Fig\. \d+\.) ',txt(p))]
check('13 English captions 9pt 110%',len(captions)==13 and all(typography(p,'한양신명조',9) and line(p,110) for p in captions))
tables=[t for t in s.iter(q(P,'tbl')) if int(t.get('rowCnt'))>1];otables=[t for t in old.iter(q(P,'tbl')) if int(t.get('rowCnt'))>1]
cells=lambda t:[txt(p) for p in t.iter(q(P,'p'))]
check('All seven data tables unchanged',len(tables)==len(otables)==7 and all(cells(a)==cells(b) for a,b in zip(tables,otables)))
check('Six original scientific images preserved',len(list(s.iter(q(P,'pic'))))==6 and {k.lower():v for k,v in bins.items()}=={k.lower():v for k,v in oldbins.items()},{'current_embedded_files':len(bins),'source_embedded_files':len(oldbins)})
mapping=json.loads((TMP/'citation_map.json').read_text(encoding='utf-8'));oldrefs=re.findall(r'<p class="ref">(.*?)</p>',MD.read_text(encoding='utf-8'))
normal=lambda t:re.sub(r'\s+','',t)
sourcebody=[p for p in list(old)[1:] if txt(p) and txt(p) not in oldrefs and not re.match(r'^\d[.]',txt(p)) and not re.match(r'^(?:Table \d+\.|Fig\. \d+\.) ',txt(p))]
currentbody=[p for p in list(s)[1:] if txt(p) and not re.match(r'^(?:[ⅠⅡⅢⅣⅤⅥ][.]|\d+[.)])',txt(p)) and txt(p)!='참고문헌' and not re.match(r'^(?:Table \d+\.|Fig\. \d+\.) ',txt(p))]
check('Body paragraph count retained',len(sourcebody)==len(currentbody),[len(sourcebody),len(currentbody)])
for a,b in zip(sourcebody,currentbody):
 expected=txt(a).replace('지도교수 확인 결과 별도 연구윤리 심의 대상이 아니다. ','')
 for occ in mapping['occurrences']:expected=expected.replace(occ['old'],occ['new'])
 assert normal(expected)==normal(txt(b)),('Body content changed',expected[:80],txt(b)[:80])
check('Body text and experimental numbers preserved apart from citation format and requested advisor omission',True)
check('Body 10pt 140% ratio95 spacing0 indent2characters',all(typography(p,'한양신명조',10) and line(p,140) and margin(p,'intent')==2000 for p in currentbody))
refs=[p for p in s if re.match(r'^\d+\) ',txt(p))]
check('41 bibliography entries in first-citation order',len(refs)==41 and [normal(txt(p)) for p in refs]==[normal(x['formatted']) for x in mapping['order']])
check('References 20pt hanging 140% justified',all(margin(p,'intent')==-2000 and line(p,140) and pp(p).find(q(H,'align')).get('horizontal')=='JUSTIFY' for p in refs))
supers=[r for p in s for r in p.findall(q(P,'run')) if cp(r).find(q(H,'supscript')) is not None and txt(E.fromstring('<p xmlns="'+P+'">'+E.tostring(r,encoding='unicode')+'</p>')).strip()]
supertxt=lambda r:''.join(''.join(n.itertext()) for n in r.findall(q(P,'t')))
check('All citation occurrences are native superscript runs',[supertxt(r) for r in supers]==[x['new'] for x in mapping['occurrences']],len(supers))
check('Native bottom-center page numbers',any(n.get('pos')=='BOTTOM_CENTER' for n in s.iter(q(P,'pageNum'))))
result={'passed':True,'checks':report,'citation_occurrences':len(supers),'reference_count':41,'pages':11,'user_overrides':['Affiliation exactly 순천향대학교 AI빅데이터학과','Addresses omitted','Advisor references omitted'],'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'template_sha256':hashlib.sha256(Path('C:/Users/parkh/Downloads/졸업논문양식_최종.hwp').read_bytes()).hexdigest()}
(OUT/'서식_검증.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'passed':True,'checks':len(report),'body_paragraphs':len(currentbody),'references':len(refs),'citation_occurrences':len(supers)},ensure_ascii=False))
