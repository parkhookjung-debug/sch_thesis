import re, sys
import fitz
SP = 'C:/Users/parkh/AppData/Local/Temp/claude/D--Assign-JIUJITSU/5ea866ed-06bb-4db5-97cd-6ee914951cb8/scratchpad/'
d = fitz.open('D:/Assign/JIUJITSU/docs/paper_submission_v1.pdf')
hit = {}
for i, p in enumerate(d):
    t = p.get_text()
    for k in ('8. 후속 실험과 향후 연구', '표 13.', '참고문헌', '부록 A.'):
        if k in t and i > 3 and k not in hit: hit[k] = i + 1
print(hit)
for n in (hit['표 13.'],):
    d[n - 1].get_pixmap(dpi=85).save(SP + 'p_ch8.png')
d[1].get_pixmap(dpi=70).save(SP + 'p_abs.png')
