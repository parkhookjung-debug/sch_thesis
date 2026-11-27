from pathlib import Path
import hashlib,json,shutil,zipfile
from format_final_template_20261124 import OUT,TMP,NAME
report=json.loads((OUT/'서식_검증.json').read_text(encoding='utf-8'));assert report['passed']
notes='''최종 양식 편집 및 검수 내역 — 2026-11-24

기준: 사용자가 제공한 졸업논문양식_최종.hwp.
기존 검토·수정 원고의 연구 내용과 실험 결과를 유지하여 새 양식에 맞춰 편집하였다.

사용자 지정 사항
소속은 순천향대학교 AI빅데이터학과로 기재하였다. 영문 소속은 Department of AI and Big Data, Soonchunhyang University로 기재하였다.
주소와 지도교수 표기는 제외하였다. 본문의 지도교수 확인에 관한 문장도 삭제하고, 자료 이용과 원본 영상 비배포에 관한 내용은 유지하였다.

서식 변경
A4, 좌우17.5mm, 상하20mm, 머리말·꼬리말15mm, 제본0mm.
본문2단, 단 간격6mm. 본문 신명조10pt, 줄간격140%, 장평95%, 자간0%, 첫 줄2글자 들여쓰기, 양쪽 정렬.
국·영문 제목 견명조16pt, 저자 중고딕11pt, 소속 신명조10pt.
기존 결과만을 요약한 초록을 추가하였다. 초록은 신명조10pt, 줄간격130%, 용지 기준 좌우25mm 여백.
대항목은 로마자Ⅰ–Ⅵ, 견고딕13pt·가운데 정렬. 중항목은 장별 아라비아 번호, 중고딕11pt·왼쪽 정렬.
장·절 제목 위아래에 한 줄에 해당하는 간격을 적용하였다.
표·그림 캡션은 영문 신명조9pt·줄간격110%. 표 위·그림 아래에 배치하였다.
표는 단 너비 안에서 조정하고, 셀 여백 및 숫자 정렬을 정리하였다. 표 제목과 표가 쪽 사이에서 분리되지 않도록 하였다.
본문 인용45곳을 위첨자 번호로 전환하고 참고문헌41편을 최초 인용 순서로 재배열하였다.
참고문헌은 저자명 : 제목, 출처, 발행년도 형식으로 정리하였다. 내어쓰기20pt·줄간격140%·양쪽 정렬을 적용하였다.
첫 쪽에는 논문집 명칭을, 이후 쪽에는 저자·축약 제목 머리말을 배치하였다. 하단 가운데에 쪽번호를 넣었다.

검수 결과
실제 설치된 한글 프로그램의 HFT 글꼴로 HWP·HWPX·PDF를 조판하였다.
원고는11쪽이다. 11쪽을 모두 이미지로 출력해 검수했고, 마지막 참고문헌 교정 뒤 재출력에서는 앞10쪽의 이미지가 동일함을 확인하고 변경된11쪽을 다시 검수하였다.
본문37문단은 인용 방식과 요청한 지도교수 언급 삭제를 제외하고 기존 문구·수치를 유지하였다.
자료 표7개의 내용과 과학 그림6개의 원본 PNG 파일이 기존 편집본과 동일함을 대조하였다.
PDF에는 원본 해상도 그림을 사용했으며, 그림 교체 전후 PDF의 텍스트가 동일함을 확인하였다.
서식·내용 보존 관련16개 자동 검증을 통과하였다. 새 추론·학습·실험은 수행하지 않았다.

기존 원고와 첨부 양식 파일은 보존하였다.
'''
(OUT/'편집_검수내역.txt').write_text(notes,encoding='utf-8-sig')
files=[OUT/(NAME+'.'+ext) for ext in ('hwp','hwpx','pdf')]+[OUT/'편집_검수내역.txt',OUT/'서식_검증.json']
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
(OUT/'파일_SHA256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
files.append(OUT/'파일_SHA256.json')
archive=OUT/'졸업논문_최종양식_20261124.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'files':len(files),'archive':str(archive),'bytes':archive.stat().st_size},ensure_ascii=False))
