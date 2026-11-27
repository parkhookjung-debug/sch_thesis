from pathlib import Path
import hashlib,json,re,sys
from pypdf import PdfReader
from docx import Document
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).parent;out=root/'output/paper_submission_v2'
manifest=json.loads((out/'revision_manifest.json').read_text(encoding='utf-8'))
original=Path(manifest['source']);md=(out/'paper_submission_v2.md').read_text(encoding='utf-8')
assert hashlib.sha256(original.read_bytes()).hexdigest()==manifest['source_sha256']
original_text=original.read_text(encoding='utf-8')
tables=lambda s:re.findall(r'(?m)^\|.*(?:\n\|.*)*',s)
before,after=tables(original_text),tables(md)
assert len(before)==len(after)==28
changed=[i+1 for i,(a,b) in enumerate(zip(before,after)) if a!=b]
assert changed==[1,13,14,16,18,22],changed
for i,(a,b) in enumerate(zip(before,after),1):
    if i!=13:
        assert re.findall(r'\d+(?:\.\d+)?',a)==re.findall(r'\d+(?:\.\d+)?',b),(i,'Table numbers changed')
doc=Document(out/'paper_submission_v2.docx');assert len(doc.tables)==28 and len(doc.inline_shapes)==10
assert len(manifest['references'])==72
assets=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md)
assert len(assets)==10 and all((out/p).exists() for p in assets)
assert '正' not in md
for token in ['−3.5~+23.5%p','192/199쌍','20/23쌍','21/22쌍','55건','35건','10건','11건','공식 evaluator와의 수치 동등성','화면 배율','처음 평가한 외부·독립 시험']:
    assert token in md,token
for token in ['정확도 63.2%','재선택 뒤에도 남는 100개는 올바른 인스턴스 안에 상대 다리가 섞인 경우다','원문 초록 미확인']:
    assert token not in md,token
reader=PdfReader(out/'paper_submission_v2.pdf')
pdftext=re.sub(r'\s','', '\n'.join(p.extract_text() for p in reader.pages))
for token in ['−3.5~+23.5%p','192/199쌍','공식 evaluator와의 수치 동등성','입력 도구에서 화면 배율에 따른 좌표 변환']:
    assert re.sub(r'\s','',token) in pdftext,token
inventory=json.loads((out/'pdf_page_inventory.json').read_text(encoding='utf-8'))
assert not inventory['missing'] and inventory['count']==len(reader.pages)
native=PdfReader(root/'tmp/submission_v2_docx_qa/paper_submission_v2_docx_render.pdf')
native_text=re.sub(r'\s','', '\n'.join(p.extract_text() for p in native.pages))
for token in ['192/199쌍','공식 evaluator와의 수치 동등성','입력 도구에서 화면 배율에 따른 좌표 변환']:
    assert re.sub(r'\s','',token) in native_text,token
result={'status':'passed','original_unchanged':True,'content_changes':len(manifest['changes']),'tables':len(doc.tables),'changed_table_positions':changed,'figures':10,'references':72,'pdf_pages':len(reader.pages),'docx_native_render_pages':len(native.pages),'new_training_or_official_evaluator_run':False,
        'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('paper_submission_v2.*') if p.is_file()}}
(out/'validation_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
