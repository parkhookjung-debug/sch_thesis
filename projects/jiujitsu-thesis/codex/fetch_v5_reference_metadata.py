import json
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen
from urllib.request import build_opener, HTTPCookieProcessor
from http.cookiejar import CookieJar

from lxml import html
from pypdf import PdfReader

OUT = Path('output/paper_template_v5')
OUT.mkdir(parents=True, exist_ok=True)
opener=build_opener(HTTPCookieProcessor(CookieJar()))


def fetch(url):
    with opener.open(Request(url, headers={'User-Agent':'ThesisBibliographyCheck/1.0'}), timeout=40) as r:
        data = r.read(12*1024*1024+1)
        if len(data)>12*1024*1024:
            raise ValueError('Reference response too large')
        return data


crossref_url = 'https://api.crossref.org/works/10.1109/TCSVT.2020.3005522'
message = json.loads(fetch(crossref_url))['message']
(OUT/'zhao_crossref.json').write_text(json.dumps(message,ensure_ascii=False,indent=2),encoding='utf-8')
print('ZHAO',json.dumps({k:message.get(k) for k in
    ('title','published-print','published-online','volume','issue','page','DOI')},ensure_ascii=False),flush=True)
tassy_url='https://api.crossref.org/works/10.62931/2959-6335_2026_1_60'
tassy=json.loads(fetch(tassy_url))['message']
(OUT/'tassybayev_crossref.json').write_text(json.dumps(tassy,ensure_ascii=False,indent=2),encoding='utf-8')
print('TASSYBAYEV',json.dumps({k:tassy.get(k) for k in
    ('title','published-print','volume','issue','page','DOI')},ensure_ascii=False),flush=True)
view = 'https://sci.journal.knus.edu.kz/index.php/journal/en/article/view/72/36'
data = fetch(view)
tree = html.fromstring(data)
links = tree.xpath('//a[contains(@class,"download")]/@href | //iframe/@src | //object/@data')
if not links:
    links = tree.xpath('//a[contains(@href,"download")]/@href')
print('PUBLISHER_LINKS',links,flush=True)
download = None
for link in links:
    candidate = urljoin(view,link)
    if candidate.startswith('https://sci.journal.knus.edu.kz/'):
        download = candidate
        break
if download is None:
    raise ValueError('Publisher PDF link not found')
pdf = fetch(download)
if not pdf.startswith(b'%PDF'):
    raise ValueError('Not a PDF')
dest=OUT/'tassybayev_publisher.pdf'; dest.write_bytes(pdf)
reader=PdfReader(dest)
for index in (0,len(reader.pages)-1):
    print('TASSYBAYEV_PAGE',index+1,reader.pages[index].extract_text(),flush=True)
(OUT/'reference_sources.json').write_text(json.dumps(dict(
    zhao=crossref_url,tassybayev_landing='https://sci.journal.knus.edu.kz/index.php/journal/en/article/view/72',
    tassybayev_pdf=download,pdf_pages=len(reader.pages)),indent=2),encoding='utf-8')
