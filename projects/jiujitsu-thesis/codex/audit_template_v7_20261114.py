from pathlib import Path
from collections import Counter
import hashlib,json,re,sys,zipfile,xml.etree.ElementTree as E
import render_template_v7_20261114 as R
sys.stdout.reconfigure(encoding='utf-8')
out=R.OUT;name=R.R.NAME;md=(out/(name+'.md')).read_text(encoding='utf-8')
source=Path('D:/Assign/JIUJITSU/docs/paper_template_v7.md');old=source.read_text(encoding='utf-8')
manifest=json.loads((out/'revision_manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['source_sha256']
def tables(t):return re.findall(r'(?m)^\|.*(?:\n\|.*)*',t)
assert len(tables(md))==len(tables(old))==7
for i,(a,b) in enumerate(zip(tables(old),tables(md)),1):
    # Data rows are identical; label/percent-unit corrections do not change results.
    nums=lambda s:re.findall(r'\d+(?:\.\d+)?','\n'.join(s.splitlines()[2:]))
    assert nums(a)==nums(b),('Table data changed',i)
assert len(re.findall(r'^<p class="ref">',md,re.M))==41
for token in ['−3.5~+23.5%p','55건','35건','11건','수정 COCO형 OKS/AP','화면 배율','244쌍 중 233쌍','34% → 13%']:
    assert token in md,token
for token in ['남은 100개는 올바른 인스턴스 안에 상대 다리가 섞인 경우다','### 4.7 표준 지표와의 차이','실사용 확인 실험을 빼면 모두 이미 본 개발 자료']:
    assert token not in md,token
H=R.patch.__globals__['H'];P=R.patch.__globals__['P'];C=R.patch.__globals__['C']
with zipfile.ZipFile(out/(name+'.hwpx')) as z:
    header=E.fromstring(z.read('Contents/header.xml'));section=E.fromstring(z.read('Contents/section0.xml'))
fonts={ff.get('lang'):{f.get('id'):(f.get('face'),f.get('type')) for f in ff} for ff in header.iter(f'{{{H}}}fontface')}
chars={cp.get('id'):cp for cp in header.iter(f'{{{H}}}charPr')};paras={p.get('id'):p for p in header.iter(f'{{{H}}}paraPr')}
def own(p):return ''.join(''.join(t.itertext()) for run in p.findall(f'{{{P}}}run') for t in run.findall(f'{{{P}}}t'))
def charprops(p):return [chars[r.get('charPrIDRef')] for r in p.findall(f'{{{P}}}run') if r.find(f'{{{P}}}t') is not None and ''.join(r.find(f'{{{P}}}t').itertext()).strip()]
def font(cp,lang):return fonts[lang][cp.find(f'{{{H}}}fontRef').get('hangul' if lang=='HANGUL' else 'latin')]
def margin(pp,key):return pp.findall(f'.//{{{H}}}margin')[0].find(f'{{{C}}}{key}').get('value')
checks=[]
def check(label,ok,details):
    checks.append(dict(item=label,passed=bool(ok),details=details));assert ok,(label,details)
for page in section.iter(f'{{{P}}}pagePr'):
    check('A4',page.get('width')=='59528' and page.get('height')=='84189',page.attrib)
    mar=page.find(f'{{{P}}}margin');check('사방 20mm·머리말/꼬리말 0',all(mar.get(k)=='5669' for k in ('left','right','top','bottom')) and mar.get('header')==mar.get('footer')=='0',mar.attrib)
col=[p for p in section.iter(f'{{{P}}}colPr') if p.get('colCount')=='2']
check('본문 2단·단 간격 8mm',bool(col) and all(p.get('sameGap')=='2268' for p in col),[p.attrib for p in col])
body=[b[1].replace('**','') for b in R.R.blocks() if b[0]=='p'];body_checked=0;chapter_checked=0
for p in section.iter(f'{{{P}}}p'):
    text=own(p);cps=charprops(p)
    if not text or not cps:continue
    if text in body:
        body_checked+=1;pp=paras[p.get('paraPrIDRef')]
        assert all(c.get('height')=='900' and font(c,'HANGUL')==('한양신명조','HFT') and font(c,'LATIN')==('한양신명조','HFT') for c in cps),text[:40]
        assert all(all(v=='2' for v in c.find(f'{{{H}}}spacing').attrib.values()) for c in cps)
        assert all(x.get('type')=='PERCENT' and x.get('value')=='145' for x in pp.iter(f'{{{H}}}lineSpacing'))
        assert margin(pp,'intent')=='1000' and margin(pp,'left')==margin(pp,'right')=='0'
        assert margin(pp,'prev')==margin(pp,'next')=='0'
        assert pp.find(f'{{{H}}}align').get('horizontal')=='JUSTIFY'
    if re.match(r'^[1-7]\. ',text):
        chapter_checked+=1;assert all(c.get('height')=='1200' and font(c,'HANGUL')==('한양중고딕','HFT') and c.find(f'{{{H}}}bold') is not None for c in cps)
check('본문 신명조 9pt·자간 2%·비율 145%·들여쓰기 10pt',body_checked==len(body),dict(checked=body_checked,expected=len(body)))
check('장 제목 중고딕 12pt 진하게',chapter_checked==7,chapter_checked)
tbls=list(section.iter(f'{{{P}}}tbl'));check('제목 표와 자료 표',len(tbls)==8,len(tbls))
for p in tbls[0].iter(f'{{{P}}}p'):
    assert all(c.get('height')=='1200' and font(c,'HANGUL')==('한양중고딕','HFT') and c.find(f'{{{H}}}bold') is not None for c in charprops(p))
for table in tbls[1:]:
    assert int(table.find(f'{{{P}}}sz').get('width'))<=22961
    for p in table.iter(f'{{{P}}}p'):
        assert not re.search('[가-힣]',own(p))
        assert all(c.get('height')=='900' and font(c,'HANGUL')==('한양신명조','HFT') for c in charprops(p))
check('표 7개: 영문·9pt·단 너비 이내',True,'7 tables')
pics=list(section.iter(f'{{{P}}}pic'));check('그림 6개',len(pics)==6,len(pics))
refs=[p for p in section.iter(f'{{{P}}}p') if margin(paras[p.get('paraPrIDRef')],'intent')=='-3000']
check('참고문헌 내어쓰기 30pt',len(refs)==41,len(refs))
assert all(margin(paras[p.get('paraPrIDRef')],'prev')==margin(paras[p.get('paraPrIDRef')],'next')=='0' for p in refs)
pdf=R.fitz.open(out/(name+'.pdf'));boxes,bad=R.P.badly_placed(pdf,R.R.blocks())
check('실제 한글 PDF의 그림·표 위/아래 배치',len(boxes)==13 and not bad,dict(objects=len(boxes),bad=bad))
captions=sorted(boxes,key=lambda c:(boxes[c][0],boxes[c][1],boxes[c][2]))
for kind,pattern,n in [('table',r'^Table (\d+)',7),('figure',r'^Fig\. (\d+)',6)]:
    sequence=[int(re.match(pattern,c).group(1)) for c in captions if re.match(pattern,c)]
    check(kind+' 번호 순서',sequence==list(range(1,n+1)),sequence)
qa=R.TMP/'final_qa';qa.mkdir(exist_ok=True)
for i,page in enumerate(pdf):page.get_pixmap(matrix=R.fitz.Matrix(2,2)).save(qa/f'page-{i+1:02}.png')
(qa/'text.txt').write_text('\n'.join(p.get_text() for p in pdf),encoding='utf-8')
result=dict(passed=True,checks=checks,pages=len(pdf),changes=len(manifest['changes']),original_unchanged=True,qa=str(qa))
(out/'validation_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
rows='\n'.join(f'| {x["item"]} | 확인 | {str(x["details"])[:180]} |' for x in checks)
(out/'양식_검증.md').write_text('v7 수정본 양식 검증 — 2026-11-14\n\n한글 프로그램에서 HFT 글꼴로 출력한 PDF와 HWPX 내부 속성을 대조했다. HWP/HWPX가 지정 글꼴·비율 줄간격을 보존하는 편집본이다.\n\n| 항목 | 결과 | 근거 |\n| --- | --- | --- |\n'+rows+'\n\nHFT 등록 이름은 한양신명조·한양중고딕이며 한글의 신명조·중고딕 지정에 대응한다. 본문 9pt, 자간 2%, 비율 145%를 사용했다. 표 글자도 9pt로 편집했다. 내용 보완과 표·그림 배치로 총 '+str(len(pdf))+'쪽이다. 최종 제출에 필요한 지도교수·담당 교수 승인은 저자가 확인해야 한다.\n',encoding='utf-8')
print(json.dumps(dict(passed=True,checks=len(checks),pages=len(pdf),body_paragraphs=body_checked,qa=str(qa)),ensure_ascii=False))
