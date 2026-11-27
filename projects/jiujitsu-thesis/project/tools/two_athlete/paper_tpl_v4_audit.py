"""Check docs/paper_template_v4.docx against the template rules by reading word/document.xml values (.venv-docs). Prints a markdown table."""
import re
import zipfile

import fitz

D = 'D:/Assign/JIUJITSU/docs/'; z = zipfile.ZipFile(D + 'paper_template_v4.docx'); x = z.read('word/document.xml').decode('utf-8')
W = lambda mm: round(mm / 25.4 * 1440)
rows = []


def ok(name, cond, val):
    rows.append((name, 'O' if cond else 'X', val))


secs = re.findall(r'<w:sectPr.*?</w:sectPr>', x, re.S)
pg = [re.search(r'<w:pgSz w:w="(\d+)" w:h="(\d+)"', s).groups() for s in secs]
mar = [dict(re.findall(r'w:(top|bottom|left|right|header|footer)="(\d+)"', re.search(r'<w:pgMar[^>]*>', s).group(0))) for s in secs]
cols = [(re.search(r'<w:cols[^>]*w:num="(\d+)"', s).group(1), re.search(r'<w:cols[^>]*w:space="(\d+)"', s).group(1)) for s in secs]
ok('A4 용지', all(p == (str(W(210)), str(W(297))) for p in pg), f'{len(secs)}개 구역 모두 {pg[0]}(twip)')
ok('여백 위·아래·왼·오른 20mm', all(all(abs(int(m[k]) - W(20)) <= 1 for k in ('top', 'bottom', 'left', 'right')) for m in mar), str(mar[0]))
ok('머리말·꼬리말 0, 쪽 번호 없음', all(m['header'] == '0' and m['footer'] == '0' for m in mar) and 'PAGE' not in x and not any(n.startswith('word/header') or n.startswith('word/footer') for n in z.namelist()), 'header=footer=0, 머리말·꼬리말 파일 없음')
ok('2단, 단 간격 8mm (첫 구역은 제목 1단)', cols[0][0] == '1' and all(c[0] == '2' and abs(int(c[1]) - W(8)) <= 1 for c in cols[1:]) and len(secs) == 2, f'구역 단 수 {[c[0] for c in cols]}, 간격 {cols[-1][1]} twip')
body = [p for p in re.findall(r'<w:p>.*?</w:p>|<w:p .*?</w:p>', x, re.S) if 'w:firstLine="200"' in p]
ok('본문 들여쓰기 10pt·좌우 0', len(body) > 30 and all('w:left="0"' in p and 'w:right="0"' in p for p in body), f'본문 문단 {len(body)}개: firstLine=200(10pt), left/right=0')
ok('본문 줄간격 145%·앞뒤 간격 0', all('w:line="348"' in p and 'w:lineRule="auto"' in p and 'w:before="0"' in p and 'w:after="0"' in p for p in body), 'line=348(1.45줄), before=after=0')
ok('본문 양쪽 정렬', all('<w:jc w:val="both"/>' in p for p in body), 'jc=both')
ok('본문 글꼴 신명조 9pt', all('w:eastAsia="HY신명조"' in p and '<w:sz w:val="18"/>' in p for p in body), 'HY신명조, sz=18(9pt)')
ok('자간 2%', all('<w:spacing w:val="4"/>' in p for p in body), 'w:spacing val=4(0.2pt)')
def all_tables(s):                                   # nested-aware list of <w:tbl> elements
    out, st = [], []
    for m in re.finditer(r'<w:tbl>|</w:tbl>', s):
        if m.group(0) == '<w:tbl>': st.append(m.start())
        else: a = st.pop(); out.append(s[a:m.end()])
    return out
tbls_all = all_tables(x); floats = [t for t in tbls_all if '<w:tblpPr' in t]
title = next(t for t in tbls_all if 'PARK, Sang-Hyun' in t and '<w:tblpPr' not in t)
tbls = [title] + [t for t in tbls_all if 'w:val="TableGrid"' in t and '<w:tblpPr' not in t]
ok('그림·표를 단 위쪽 고정 개체로(양식 11)', len(floats) == 13 and all('w:vertAnchor="margin"' in t and 'w:tblpYSpec="top"' in t and '<w:tblOverlap w:val="never"/>' in t for t in floats), f'떠 있는 틀 {len(floats)}개: 기준=여백 위, 겹침 금지')
ok('제목 표 1×1·테두리 없음·가운데·떠 있지 않음', title.count('<w:tc>') == 1 and title.count('w:val="nil"') >= 6 and '<w:jc w:val="center"/>' in title and 'tblpPr' not in title, '1칸, 테두리 nil, 가운데, tblpPr 없음(자리차지)')
tt = re.findall(r'<w:t[^>]*>([^<]*)</w:t>', title)
ok('제목 표 내용·중고딕 진하게 12pt', len(tt) == 4 and tt[3] == 'PARK, Sang-Hyun' and title.count('w:eastAsia="HY중고딕"') == 4 and title.count('<w:b/>') >= 4 and title.count('<w:sz w:val="24"/>') == 4, ' / '.join(tt[:1] + tt[2:]))
gap = re.search(r'</w:tbl>\s*<w:p>.*?<w:spacing[^>]*w:after="(\d+)"', x, re.S)
ok('제목 표 아래 8mm', gap and abs(int(gap.group(1)) - W(8)) <= 2, f'after={gap.group(1) if gap else None} twip')
heads = re.findall(r'<w:p>(?:(?!</w:p>).)*?w:eastAsia="HY중고딕"(?:(?!</w:p>).)*?<w:t[^>]*>(\d+\. [^<]*)</w:t>', x, re.S)
ok('장 제목 형식·중고딕 진하게 12pt', heads == ['1. 서론', '2. 이론적 배경', '3. 재료 및 방법', '4. 결과', '5. 고찰', '6. 결론', '7. 참고문헌'], ', '.join(heads))
secs_t = re.findall(r'<w:t[^>]*>(\d+\.\d+ [^<]*)</w:t>', x)
ok('절 제목 "2.1 ..." 형식', len(secs_t) >= 15 and all(not re.match(r'\d+\.\d+\.', s) for s in secs_t), f'{len(secs_t)}개, 예: {secs_t[0]}')
caps = re.findall(r'<w:t[^>]*>((?:Table|Fig\.) \d+\.[^<]*)</w:t>', x)
figc = [c for c in caps if c.startswith('Fig.')]; tabc = [c for c in caps if c.startswith('Table')]
ok('그림 제목 "Fig. n." 마침표로 끝', len(figc) == 6 and all(c.rstrip().endswith('.') for c in figc), f'{len(figc)}개')
ok('표 제목 "Table n." 마침표 없음', len(tabc) == 7 and all(not c.rstrip().endswith('.') for c in tabc), f'{len(tabc)}개')
tk = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', ''.join(tbls[1:])))
ok('표 안 글자 영문(한글 없음)', not re.search('[가-힣]', tk), '표 7개 칸 전부')
ok('표 폭 고정(단 너비 81mm 이내)', all('w:type="fixed"' in t for t in tbls[1:]) and all(int(re.search(r'<w:tblW[^>]*w:w="(\d+)"', t).group(1)) <= W(81) for t in tbls[1:]), '7개 모두 tblLayout fixed, 80mm')
pics = re.findall(r'<wp:inline.*?</wp:inline>', x, re.S); anchors = x.count('<wp:anchor')
cx = [int(c) for c in re.findall(r'<wp:extent cx="(\d+)"', x)]
ok('그림 크기 단 너비 이내(틀 안 인라인)', len(pics) == 6 and anchors == 0 and max(cx) <= 81 * 36000, f'인라인 {len(pics)}개, 떠 있는 그림 {anchors}개, 최대 폭 {max(cx) / 36000:.0f}mm')
txt = ''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', x))
body_txt = txt.split('7. 참고문헌')[0]
bad_sp = re.findall(r'[A-Za-z가-힣.] \((?:\d{4})\)', body_txt)
ok('본문 인용: 이름과 괄호 붙여 쓰기', not bad_sp, f'띄어 쓴 곳 {len(bad_sp)}')
paren = re.findall(r'\(([^()]*\d{4}[a-z]?(?:; [^()]*\d{4}[a-z]?)*)\)', body_txt)
order_ok = all([int(y[:4]) for y in re.findall(r'(\d{4})[a-z]?(?=;|$)', p)] == sorted(int(y[:4]) for y in re.findall(r'(\d{4})[a-z]?(?=;|$)', p)) for p in paren)
ok('괄호 인용: 저자, 연도 / 연도순·세미콜론', order_ok, f'괄호 인용 {len(paren)}곳')
refs = re.findall(r'<w:ind w:left="600" w:right="0" w:hanging="600"/>.*?</w:p>', x, re.S)
rtxt = [''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', r)) for r in refs]
ok('참고문헌 내어쓰기 30pt·문헌 사이 빈 줄 없음', len(rtxt) == 40, f'{len(rtxt)}개 (left=600, hanging=600 twip)')
ko = [r for r in rtxt if re.match('[가-힣]', r)]; en = [r for r in rtxt if not re.match('[가-힣]', r)]
ok('참고문헌 순서: 국문(가나다) → 영문(알파벳)', rtxt[:len(ko)] == ko and ko == sorted(ko) and en == sorted(en, key=str.lower), f'국문 {len(ko)}, 영문 {len(en)}')
ok('참고문헌 저자 생략 없음(et al. 없음)', not any('et al' in r for r in rtxt), 'et al. 0개')
ok('참고문헌 DOI 없음(양식 항목 아님)', not any('doi' in r.lower() for r in rtxt), 'doi 0개')
ok('인터넷 자료에 참고한 날짜(양식 예 "(2016.10.26.)" 형식)', all(re.search(r'\(\d{4}\.\d{2}\.\d{2}\.\)', r) for r in rtxt if 'http' in r), [r[:40] for r in rtxt if 'http' in r][0])
ok('감사의 글·초록·부록 없음', not re.search('감사의 글|초록|부록', txt), '')
n = len(fitz.open(D + 'paper_template_v4.pdf'))
print('| 항목 | 결과 | 값 |\n| --- | --- | --- |'); [print(f'| {a} | {b} | {c} |') for a, b, c in rows]; print('pages', n, 'fails', [a for a, b, _ in rows if b == 'X'])
