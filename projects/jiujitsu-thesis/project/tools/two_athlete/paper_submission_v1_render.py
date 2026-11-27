"""Render docs/paper_submission_v1.md -> .html/.pdf (table of contents with page numbers, page numbers in the footer) and .docx (.venv-docs).
PDF: Edge headless print, two passes (second pass fills the contents page numbers), then PyMuPDF stamps the footer."""
import base64
from pathlib import Path
import re
import subprocess
import sys
import time

import fitz
import markdown

sys.path.insert(0, str(Path(__file__).parent))
DOCS = Path('D:/Assign/JIUJITSU/docs'); NAME = 'paper_submission_v1'; SRC = DOCS/f'{NAME}.md'
EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'Malgun Gothic', sans-serif; font-size: 10pt; line-height: 1.6; color: #111; }
h2 { font-size: 13pt; margin: 18px 0 6px 0; border-bottom: 1px solid #999; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12px 0 4px 0; page-break-after: avoid; }
table { border-collapse: collapse; margin: 6px 0 10px 0; font-size: 8.3pt; page-break-inside: avoid; max-width: 100%; }
th, td { border: 1px solid #aaa; padding: 2px 5px; vertical-align: top; }
th { background: #eef2f7; }
td { word-break: normal; overflow-wrap: break-word; }
img { max-width: 100%; display: block; margin: 6px auto 2px auto; page-break-inside: avoid; }
code { font-size: 8.5pt; background: #f4f4f4; padding: 0 2px; word-break: break-all; }
.brk { page-break-before: always; }
.cover { height: 245mm; display: flex; flex-direction: column; align-items: center; text-align: center; page-break-after: always; }
.c-kind { font-size: 15pt; margin-top: 35mm; letter-spacing: 6px; }
.c-title { font-size: 19pt; font-weight: bold; line-height: 1.5; margin-top: 22mm; padding: 0 6mm; word-break: keep-all; }
.tb { page-break-inside: avoid; }
.big table { page-break-inside: auto; font-size: 7.4pt; width: 100%; }
.big td, .big th { word-break: keep-all; padding: 1px 3px; }
.big thead { display: table-header-group; }
.big tr { page-break-inside: avoid; }
.c-who { font-size: 13pt; margin-top: auto; line-height: 1.8; }
.c-adv { font-size: 12pt; margin-top: 5mm; }
.c-date { font-size: 12pt; margin: 12mm 0 18mm 0; }
.toc div { display: flex; font-size: 9.6pt; line-height: 1.5; }
.toc .l2 { font-weight: bold; margin-top: 2px; }
.toc .l3 { padding-left: 14px; font-size: 9pt; }
.toc .dots { flex: 1; border-bottom: 1px dotted #888; margin: 0 4px 5px 4px; }
"""
BREAK = ('초록', 'Abstract', '1. 서론', '참고문헌', '부록 A.')


def headings(md):
    return [(len(m.group(1)), m.group(2).strip()) for m in re.finditer(r'^(##|###) (.+)$', md, re.M)]


def toc_html(hs, pages):
    rows = ['<h2 class="brk">목차</h2><div class="toc">']
    for lv, t in hs:
        if t in ('초록', 'Abstract'): continue
        rows.append(f'<div class="l{lv}"><span>{t}</span><span class="dots"></span><span>{pages.get(t, "")}</span></div>')
    return '\n'.join(rows) + '</div>'


def html_for(md, pages):
    def img(m):
        p = (DOCS/m.group(2)).resolve()
        return f'![{m.group(1)}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})'
    hs = headings(md); md2 = md.replace('<!--TOC-->', toc_html(hs, pages)); md2 = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', img, md2)
    h = markdown.markdown(md2, extensions=['tables', 'md_in_html'])
    for t in BREAK: h = re.sub(rf'<h2>({re.escape(t)}[^<]*)</h2>', r'<h2 class="brk">\1</h2>', h)
    def wrap(m):
        big = m.group(0).count('<tr>') > 28
        return f'<div class="{"big" if big else "tb"}">{m.group(0)}</div>'
    h = re.sub(r'<p>표 [0-9A-Z]+[a-z]?\.[^<]*</p>\s*<table>.*?</table>', wrap, h, flags=re.S)
    return f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>졸업논문</title><style>{CSS}</style></head><body>{h}</body></html>'


def pdf(html, out):
    p = DOCS/f'{NAME}.html'; p.write_text(html, encoding='utf-8')
    subprocess.run([EDGE, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}', 'file:///' + str(p).replace('\\', '/')], capture_output=True, timeout=180); time.sleep(1)


def find_pages(path, hs):
    d = fitz.open(path); pg = []
    for p in d:
        s = ''.join(sp['text'] for b in p.get_text('dict')['blocks'] for ln in b.get('lines', []) for sp in ln['spans'] if sp['size'] >= 10.9)
        pg.append(re.sub(r'\s', '', s))
    out = {}; start = 0
    for lv, t in hs:
        k = re.sub(r'\s', '', t)
        for i in range(start, len(pg)):
            if i < 4 and t not in ('초록', 'Abstract'): continue     # skip cover/abstract/contents pages
            if k in pg[i]: out[t] = i + 1; start = i; break
    return out, len(d)


def stamp(src, dst):
    d = fitz.open(src)
    for i, p in enumerate(d):
        if i == 0: continue
        w = p.rect.width; t = str(i + 1); p.insert_text((w / 2 - 3 * len(t), p.rect.height - 22), t, fontsize=9, fontname='helv', color=(0.3, 0.3, 0.3))
    d.save(dst, garbage=3, deflate=True)


def main():
    md = SRC.read_text(encoding='utf-8'); hs = headings(md); tmp = DOCS/f'{NAME}_tmp.pdf'
    pdf(html_for(md, {}), tmp); pages, n = find_pages(tmp, hs)
    pdf(html_for(md, pages), tmp); pages2, n2 = find_pages(tmp, hs)
    if pages2 != pages: pdf(html_for(md, pages2), tmp); pages2, n2 = find_pages(tmp, hs)
    miss = [t for _, t in hs if t not in pages2]; stamp(tmp, DOCS/f'{NAME}.pdf'); tmp.unlink()
    print('pages', n2, 'missing headings', miss); print({k: v for k, v in pages2.items() if k.startswith(('1.', '8.', '10.', '참고', '부록'))})


if __name__ == '__main__':
    main()
