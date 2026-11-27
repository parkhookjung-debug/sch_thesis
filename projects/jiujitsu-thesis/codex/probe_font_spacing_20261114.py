from pathlib import Path
import zipfile,xml.etree.ElementTree as E
import render_template_v7_20261114 as R
H=R.patch.__globals__['H'];P=R.patch.__globals__['P']
base=R.TMP/'native/gothic_native_test.hwpx'
for name,spacing,bold in [('plain12',0,False),('bold12',0,True),('bold12_space2',2,True)]:
    with zipfile.ZipFile(base) as z:parts={n:z.read(n) for n in z.namelist()}
    h=E.fromstring(parts['Contents/header.xml'])
    cp=h.findall(f'.//{{{H}}}charPr')[-1];cp.set('height','1200')
    for s in cp.findall(f'{{{H}}}spacing'):
        for k in s.attrib:s.set(k,str(spacing))
    if bold:E.SubElement(cp,f'{{{H}}}bold')
    parts['Contents/header.xml']=E.tostring(h,encoding='utf-8',xml_declaration=True)
    out=R.TMP/f'native/{name}.hwpx'
    with zipfile.ZipFile(out,'w') as z:
        for n,d in parts.items():z.writestr(n,d)
    pdf=out.with_suffix('.pdf');R.native(out,[(pdf,'PDF')]);r=R.fitz.open(pdf)
    r[0].get_pixmap(matrix=R.fitz.Matrix(2,2),clip=R.fitz.Rect(40,40,550,120)).save(out.with_suffix('.png'))
    print(name,repr(r[0].get_text()),flush=True)
