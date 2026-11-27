import re
T = 'D:/Assign/JIUJITSU/tools/two_athlete/'; Dd = 'D:/Assign/JIUJITSU/docs/'
# 1) chapter names in the template's words
p = Dd + 'paper_template_v4_src.md'; s = open(p, encoding='utf-8').read()
for a, b in (('## 2. 관련 연구', '## 2. 이론적 배경'), ('## 3. 자료 및 방법', '## 3. 재료 및 방법'), ('2장은 관련 연구를, 3장은 자료와 평가 방법을', '2장은 이론적 배경을, 3장은 재료와 평가 방법을')):
    assert s.count(a) == 1, a; s = s.replace(a, b)
open(p, 'w', encoding='utf-8').write(s)
# 2) references: no DOI (not in the template), article number where there are no pages, access date for the online item
p = T + 'paper_tpl_v4_build.py'; s = open(p, encoding='utf-8').read()
s = s.replace("Orthop. J. Sports Med., 9(12), doi:10.1177/23259671211062568.'", "Orthop. J. Sports Med., 9(12), 23259671211062568.'")
s = s.replace("version 11.0.0, https://github.com/ultralytics/ultralytics.'", "version 11.0.0, https://github.com/ultralytics/ultralytics, (2026.09.11).'")
s = re.sub(r", doi:[^']*?\.'", ".'", s)
assert 'doi:' not in s.split('KO = ')[0], 'doi left'
open(p, 'w', encoding='utf-8').write(s)
# 3) render: 자간 2% on body text, captions 9 pt, 8 mm before the author name in the title block
p = T + 'paper_tpl_v4_render.py'; s = open(p, encoding='utf-8').read()
s = s.replace("            r = p.add_run(part); font(r, name or MYEONG, size, base_bold or k % 2 == 1)",
              "            r = p.add_run(part); font(r, name or MYEONG, size, base_bold or k % 2 == 1)\n            if size >= 9: spacing(r, 4)          # 자간 2% of 9 pt = 0.18 pt = 3.6 twentieths")
s = s.replace("e = OxmlElement('w:spacing'); e.set(qn('w:val'), str(val)); run._element.get_or_add_rPr().append(e)",
              "e = OxmlElement('w:spacing'); e.set(qn('w:val'), str(val)); run._element.get_or_add_rPr().append(e)")
s = s.replace("runs(c, b[2], 8.5)", "runs(c, b[2], 9)").replace("runs(c, b[1], 8.5)", "runs(c, b[1], 9)")
s = s.replace("p.paragraph_format.space_before = Pt(6 if k == 2 else 0)", "p.paragraph_format.space_before = Mm(8) if k == 2 else Pt(0)")
s = s.replace(".title .gap { height: 6pt; }", ".title .gap { height: 8mm; }")
s = s.replace(".cap { text-indent: 0; font-size: 8.5pt;", ".cap { text-indent: 0; font-size: 9pt;").replace(".tcap { text-indent: 0; font-size: 8.5pt;", ".tcap { text-indent: 0; font-size: 9pt;")
open(p, 'w', encoding='utf-8').write(s); print('ok')
