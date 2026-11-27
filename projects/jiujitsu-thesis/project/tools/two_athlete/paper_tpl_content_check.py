"""Content checks on a template-format Word file (read-only, .venv-docs): citations vs reference list (both ways, years), Table/Fig numbering and
first-mention order, term consistency, English title/name. Usage: paper_tpl_content_check.py <docx>"""
import re
import sys
import zipfile

x = zipfile.ZipFile(sys.argv[1]).read('word/document.xml').decode('utf-8')
paras = [''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)) for p in re.findall(r'<w:p[ >].*?</w:p>', x, re.S)]
txt = '\n'.join(paras); body, refs_txt = txt.split('7. 참고문헌')
refs = [p for p in refs_txt.split('\n') if p.strip()]
# citation keys in the body: "Name et al.(2021)", "A와 B(2017)", "(Name et al., 2021; ...)", Korean "이름 등(2025)"
cites = set()
for m in re.finditer(r'([A-Z][\w\-ščöüé ]+?|[가-힣]+)(?: et al\.| 등)?(?:와 [A-Z][\w\-ščöüé]+| and [A-Z][\w\-ščöüé]+|과 [가-힣]+)?\(?,? ?\(?(\d{4})[a-z]?\)?', body):
    pass
for grp in re.findall(r'\(([^()]*\d{4}[a-z]?)\)', body):
    for part in grp.split(';'):
        mm = re.search(r'([^\s,(]+)(?: et al\.| 등| and [^\s,]+)?, (\d{4})', part.strip())
        if mm: cites.add((mm.group(1), mm.group(2)))
for mm in re.finditer(r'([A-Za-z가-힣\-]+)(?: et al\.| 등|와 [A-Za-z가-힣\-]+|과 [가-힣]+)?\((\d{4})[a-z]?\)', body):
    cites.add((mm.group(1), mm.group(2)))
reflist = []
for r in refs:
    mm = re.match(r'([^,(]+?)(?:,| ?\()', r); y = re.search(r'\((\d{4})\)', r)
    if mm and y: reflist.append((mm.group(1).strip(), y.group(1)))
first = lambda s: s.split()[-1] if re.match('[A-Za-z]', s) else s
refkeys = {(a.split(',')[0].strip(), y) for a, y in reflist}
norm_c = {(c.replace('Cuevas', 'Cuevas Velasquez') if c == 'Velasquez' else c, y) for c, y in cites}
print('references', len(refs), 'distinct citations', len(norm_c))
print('cited but not listed:', sorted(c for c in norm_c if c not in refkeys and not any(c[0] in k[0] and c[1] == k[1] for k in refkeys)))
print('listed but not cited:', sorted(k for k in refkeys if not any(c[1] == k[1] and (c[0] in k[0] or k[0] in c[0]) for c in norm_c)))
# numbering and first mention order
for lab in ('Table', 'Fig.'):
    caps = [int(n) for n in re.findall(rf'^{re.escape(lab)} (\d+)\.', txt, re.M)]
    ment = []
    for n in re.findall(rf'{re.escape(lab)} (\d+)(?!\.)', body):
        if int(n) not in ment: ment.append(int(n))
    print(lab, 'captions', caps, 'first-mention order', ment)
for bad in ('엉덩이', '상대혼입', '소유권 오류율', '홀드아웃'):
    if bad in body: print('term to fix:', bad, body.count(bad))
print('English name ok:', 'PARK, Sang-Hyun' in txt, '| title starts:', paras[[i for i, p in enumerate(paras) if p.startswith('Position')][0]][:60] if any(p.startswith('Position') for p in paras) else None)
