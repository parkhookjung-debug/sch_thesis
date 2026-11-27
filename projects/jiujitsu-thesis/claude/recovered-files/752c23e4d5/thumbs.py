import sys
import fitz
SP = 'C:/Users/parkh/AppData/Local/Temp/claude/D--Assign-JIUJITSU/5ea866ed-06bb-4db5-97cd-6ee914951cb8/scratchpad/'
d = fitz.open('D:/Assign/JIUJITSU/docs/paper_submission_v1.pdf'); print(len(d))
# contact sheets: 12 pages each
n = len(d); per = 12
for s in range(0, n, per):
    W, H = 300, 424; sheet = fitz.open(); pg = sheet.new_page(width=W * 6, height=H * 2)
    for k, i in enumerate(range(s, min(n, s + per))):
        r = fitz.Rect(W * (k % 6), H * (k // 6), W * (k % 6 + 1), H * (k // 6 + 1)); pg.show_pdf_page(r, d, i)
    pg.get_pixmap(dpi=72 * 0.95).save(SP + f'sheet_{s // per}.png')
