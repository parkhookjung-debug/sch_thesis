"""Read-only comparison of the user's v5 Word file with v4: paragraph text diff, reference changes, table cells, and numbers vs v1 (.venv-docs)."""
import difflib
import re
import zipfile

D = 'D:/Assign/JIUJITSU/docs/'


def paras(name):
    x = zipfile.ZipFile(D + name).read('word/document.xml').decode('utf-8')
    ps = re.findall(r'<w:p[ >].*?</w:p>', x, re.S)
    out = [''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)) for p in ps]
    return [o for o in out if o.strip()], x


a, xa = paras('paper_template_v4.docx'); b, xb = paras('paper_template_v5.docx')
print('paragraphs v4', len(a), 'v5', len(b))
ja, jb = '\n'.join(a), '\n'.join(b)
sm = difflib.SequenceMatcher(None, re.sub(r'\s+', '', ja), re.sub(r'\s+', '', jb), autojunk=False)
na, nb = re.sub(r'\s+', '', ja), re.sub(r'\s+', '', jb)
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op != 'equal': print(op, repr(na[max(0, i1 - 25):i2 + 5][:160]), '->', repr(nb[max(0, j1 - 25):j2 + 5][:160]))
refs = lambda x: [''.join(re.findall(r'<w:t[^>]*>([^<]*)</w:t>', p)) for p in re.findall(r'<w:p[ >].*?</w:p>', x, re.S) if 'w:hanging="600"' in p]
print('doi in v5 refs:', [r[:60] for r in refs(xb) if 'doi' in r.lower()])
v1 = open(D + 'paper_submission_v1.md', encoding='utf-8').read()
t = jb.split('7. 참고문헌')[0]
t = re.sub(r'\([^()]*\d{4}[a-z]?\)', '', t); t = re.sub(r'\(\d{4}[a-z]?\)', '', t)
num = lambda s: set(re.findall(r'\d+(?:[.,]\d+)*', s))
print('numbers in v5 body not in v1:', sorted(num(t) - num(v1), key=lambda z: float(z.replace(',', ''))))
