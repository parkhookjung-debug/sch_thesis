from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).parent;out=ROOT/'output/paper_template_v7_revised_20261114';name='paper_template_v7_revised'
report=json.loads((out/'validation_report.json').read_text(encoding='utf-8'));assert report['passed']
deliver=[out/(name+e) for e in ('.hwp','.hwpx','.pdf','.md')]+[out/'검토_수정내역.md',out/'양식_검증.md']
assert all(p.exists() for p in deliver)
assert (out/(name+'.hwp')).read_bytes()[:8]==bytes.fromhex('d0cf11e0a1b11ae1')
with zipfile.ZipFile(out/(name+'.hwpx')) as z:assert z.testzip() is None
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in deliver}
(out/'delivery_sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
bundle=out/'졸업논문_v7_수정본_20261114.zip'
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for p in deliver:z.write(p,p.name)
    for p in (out/(name+'_assets')).glob('*'):z.write(p,str(p.relative_to(out)))
    z.write(out/'delivery_sha256.json','delivery_sha256.json')
print(bundle)
