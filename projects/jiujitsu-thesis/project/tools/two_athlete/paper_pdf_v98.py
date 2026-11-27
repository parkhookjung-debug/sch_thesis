"""v98 (.venv-maskpose, has `markdown`): docs/paper_draft_v92.md -> docs/paper_draft_v92.html (images as absolute file URIs).
PDF: Edge headless --print-to-pdf (run from PowerShell, see main output)."""
from pathlib import Path
import re
import sys

import markdown

DOCS = Path('D:/Assign/JIUJITSU/docs')
CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'Malgun Gothic', sans-serif; font-size: 10pt; line-height: 1.55; color: #111; }
h1 { font-size: 16pt; line-height: 1.35; margin: 0 0 8px 0; }
h2 { font-size: 13pt; margin: 18px 0 6px 0; border-bottom: 1px solid #999; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 12px 0 4px 0; page-break-after: avoid; }
table { border-collapse: collapse; margin: 6px 0 10px 0; font-size: 8.3pt; page-break-inside: avoid; max-width: 100%; }
th, td { border: 1px solid #aaa; padding: 2px 5px; vertical-align: top; }
th { background: #eef2f7; }
td { word-break: break-word; }
img { max-width: 100%; display: block; margin: 6px auto 2px auto; page-break-inside: avoid; }
blockquote { color: #555; border-left: 3px solid #ccc; margin: 6px 0; padding-left: 8px; font-size: 9pt; }
code { font-size: 8.5pt; background: #f4f4f4; padding: 0 2px; word-break: break-all; }
"""


def main(name='paper_draft_v92'):
    src = DOCS/f'{name}.md'; md = src.read_text(encoding='utf-8')
    def absimg(m):
        import base64
        p = (DOCS/m.group(2)).resolve()
        return f'![{m.group(1)}](data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()})'   # embedded: no file access needed
    md = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', absimg, md)
    html = markdown.markdown(md, extensions=['tables'])
    out = DOCS/f'{name}.html'
    out.write_text(f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{name}</title><style>{CSS}</style></head><body>{html}</body></html>', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
