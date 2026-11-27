"""Apply the original HWP template's real HFT fonts and native spacing."""
from pathlib import Path
import copy,io,json,sys,zipfile,xml.etree.ElementTree as E
H='http://www.hancom.co.kr/hwpml/2011/head';P='http://www.hancom.co.kr/hwpml/2011/paragraph';C='http://www.hancom.co.kr/hwpml/2011/core'
def patch(source,target,coltop=()):
    with zipfile.ZipFile(source) as z:
        parts={n:z.read(n) for n in z.namelist()}
    for data in [parts['Contents/header.xml'],parts['Contents/section0.xml']]:
        for _,(prefix,url) in E.iterparse(io.BytesIO(data),events=['start-ns']):
            try:E.register_namespace(prefix,url)
            except ValueError:pass
    h=E.fromstring(parts['Contents/header.xml']);s=E.fromstring(parts['Contents/section0.xml'])
    compatible=h.find(f'{{{H}}}compatibleDocument')
    if compatible is not None:
        compatible.set('targetProgram','HWP201X')
        layout=compatible.find(f'{{{H}}}layoutCompatibility')
        if layout is not None:layout.clear()
    fontfaces=h.findall(f'.//{{{H}}}fontface');fontmap={}
    for ff in fontfaces:
        lang=ff.get('lang');old={f.get('id'):f.get('face') for f in ff}
        ids={}
        faces=('한양신명조','한양중고딕') if lang in ('HANGUL','LATIN') else ('신명조','중고딕')
        for name in faces:
            i=str(max(map(int,old),default=-1)+1+len(ids));f=E.Element(f'{{{H}}}font',id=i,face=name,type='HFT',isEmbedded='0')
            E.SubElement(f,f'{{{H}}}typeInfo',familyType='FCAT_GOTHIC' if '고딕' in name else 'FCAT_MYUNGJO',weight='0',proportion='0',contrast='0',strokeVariation='0',armStyle='0',letterform='0',midline='0',xHeight='0')
            ff.append(f);ids[name]=i
        ff.set('fontCnt',str(len(ff)));fontmap[lang]=(old,ids)
    # Existing v7 has a distinct font for Gothic title/chapter runs.
    for cp in h.findall(f'.//{{{H}}}charPr'):
        fr=cp.find(f'{{{H}}}fontRef')
        if fr is None:continue
        old_hangul=fontmap['HANGUL'][0].get(fr.get('hangul'),'')
        gothic=any(x in old_hangul for x in ('돋움','고딕','Gothic','Dotum'))
        face='한양중고딕' if gothic else '한양신명조'
        cp.set('useFontSpace','0')
        cp.set('textColor','#000000')
        for key,lang in [('hangul','HANGUL'),('latin','LATIN'),('hanja','HANJA'),('japanese','JAPANESE'),('other','OTHER'),('symbol','SYMBOL'),('user','USER')]:
            if lang not in ('HANGUL','LATIN'):continue
            lang_face=face if lang in ('HANGUL','LATIN') else face.removeprefix('한양')
            fr.set(key,fontmap[lang][1][lang_face])
        for spacing in cp.findall(f'{{{H}}}spacing'):
            for k in spacing.attrib:spacing.set(k,'2')
    # The source uses fixed Word spacing as a workaround. In HWPX use native 145%.
    for pp in h.findall(f'.//{{{H}}}paraPr'):
        for ls in pp.findall(f'.//{{{H}}}lineSpacing'):
            if ls.get('type')=='FIXED':ls.set('type','PERCENT');ls.set('value','145');ls.set('unit','HWPUNIT')
    # Native HWP units are 1/100 pt; use the nearest representable metric values.
    for page in s.iter(f'{{{P}}}pagePr'):
        page.set('width','59528');page.set('height','84189')
        margin=page.find(f'{{{P}}}margin')
        if margin is not None:
            for key in ('left','right','top','bottom'):margin.set(key,'5669')
            for key in ('header','footer','gutter'):margin.set(key,'0')
    for col in s.iter(f'{{{P}}}colPr'):
        if col.get('colCount')=='2':col.set('sameGap','2268')
    for table in s.iter(f'{{{P}}}tbl'):
        if int(table.get('rowCnt','0'))<2:continue
        table.set('pageBreak','NONE')
        outer=table.find(f'{{{P}}}outMargin')
        if outer is not None:outer.set('bottom','400')
        for cell in table.iter(f'{{{P}}}tc'):
            cell.set('hasMargin','1')
            margin=cell.find(f'{{{P}}}cellMargin')
            if margin is not None:
                margin.set('left','100');margin.set('right','100')
                margin.set('top','200');margin.set('bottom','200')
    # Remove inherited Word paragraph-after spacing inside the title block.
    # The template specifies an 8-mm gap before the author, without an extra
    # Normal-style paragraph gap between the title/name lines.
    title_table=next(s.iter(f'{{{P}}}tbl'))
    para_properties=h.find(f'.//{{{H}}}paraProperties')
    prs={x.get('id'):x for x in para_properties}
    next_id=max(map(int,prs))+1
    for i,p in enumerate(title_table.iter(f'{{{P}}}p')):
        pr=copy.deepcopy(prs[p.get('paraPrIDRef')]);pr.set('id',str(next_id));p.set('paraPrIDRef',str(next_id));next_id+=1
        for margin in pr.findall(f'.//{{{H}}}margin'):
            for value in margin:
                if value.tag==f'{{{C}}}prev':value.set('value','2268' if i==2 else '0')
                if value.tag==f'{{{C}}}next':value.set('value','0')
        for ls in pr.findall(f'.//{{{H}}}lineSpacing'):
            ls.set('type','PERCENT');ls.set('value','145');ls.set('unit','HWPUNIT')
        para_properties.append(pr)
    para_properties.set('itemCnt',str(len(para_properties)))
    paragraphs=list(s.iter(f'{{{P}}}p'))
    for i,p in enumerate(paragraphs):
        own=''.join(''.join(t.itertext()) for run in p.findall(f'{{{P}}}run') for t in run.findall(f'{{{P}}}t'))
        if own in coltop:
            targetp=paragraphs[i-1] if own.startswith('Fig.') else p
            targetp.set('columnBreak','1')
    # Remove imported line-position caches so native HWP recalculates with HFT metrics.
    for parent in s.iter():
        for child in list(parent):
            if child.tag==f'{{{P}}}linesegarray':parent.remove(child)
    parts['Contents/header.xml']=E.tostring(h,encoding='utf-8',xml_declaration=True)
    parts['Contents/section0.xml']=E.tostring(s,encoding='utf-8',xml_declaration=True)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w') as z:
        for n,b in parts.items():z.writestr(n,b,compress_type=zipfile.ZIP_STORED if n=='mimetype' else zipfile.ZIP_DEFLATED)
    return target
if __name__=='__main__':print(patch(*sys.argv[1:3]))
