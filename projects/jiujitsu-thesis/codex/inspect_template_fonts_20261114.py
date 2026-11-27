from pathlib import Path
import struct,zlib,re,json,sys
from PIL import ImageFont
sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).parent/'tmp/v7_review_20261114';root.mkdir(parents=True,exist_ok=True)
path=Path('D:/Assign/JIUJITSU/docs/template/졸업논문_양식.hwp');b=path.read_bytes()
u=lambda at:struct.unpack_from('<I',b,at)[0]
sec=1<<struct.unpack_from('<H',b,30)[0];mini=1<<struct.unpack_from('<H',b,32)[0]
sector=lambda n:b[(n+1)*sec:(n+2)*sec]
fatids=[x for x in struct.unpack_from('<109I',b,76) if x<0xfffffff0]
fat=[]
for n in fatids:fat+=list(struct.unpack('<'+'I'*(sec//4),sector(n)))
def chain(n,tab= fat,unit=sec,data=None):
    out=b'';seen=set()
    while n<0xfffffff0 and n not in seen:
        seen.add(n);out+=sector(n) if data is None else data[n*unit:(n+1)*unit];n=tab[n]
    return out
directory=chain(u(48));entries=[]
for at in range(0,len(directory),128):
    e=directory[at:at+128];l=struct.unpack_from('<H',e,64)[0]
    if l:entries.append(dict(name=e[:l-2].decode('utf-16le'),kind=e[66],start=struct.unpack_from('<I',e,116)[0],size=struct.unpack_from('<Q',e,120)[0]))
rt=next(e for e in entries if e['kind']==5);minidata=chain(rt['start']);mfb=chain(u(60));mf=list(struct.unpack('<'+'I'*(len(mfb)//4),mfb))
streams={e['name']:(chain(e['start'],mf,mini,minidata) if e['size']<4096 else chain(e['start']))[:e['size']] for e in entries if e['kind']==2}
(root/'template_original_text.txt').write_text(streams['PrvText'].decode('utf-16le'),encoding='utf-8')
compressed=struct.unpack_from('<I',streams['FileHeader'],36)[0]&1
di=zlib.decompress(streams['DocInfo'],-15) if compressed else streams['DocInfo']
fonts=[];i=0
while i+4<=len(di):
    h=struct.unpack_from('<I',di,i)[0];i+=4;tag=h&1023;size=h>>20
    if size==4095:size=struct.unpack_from('<I',di,i)[0];i+=4
    d=di[i:i+size];i+=size
    if tag==19:
        l=struct.unpack_from('<H',d,1)[0];fonts.append(d[3:3+2*l].decode('utf-16le'))
print('TEMPLATE TEXT\n'+streams['PrvText'].decode('utf-16le'));print('TEMPLATE FONTS',fonts)
body=zlib.decompress(streams['Section0'],-15) if compressed else streams['Section0'];i=0;paras=[]
while i+4<=len(body):
    h=struct.unpack_from('<I',body,i)[0];i+=4;tag=h&1023;size=h>>20
    if size==4095:size=struct.unpack_from('<I',body,i)[0];i+=4
    d=body[i:i+size];i+=size
    if tag==67:
        t=d.decode('utf-16le');j=0;s=''
        while j<len(t):
            c=ord(t[j])
            if c>=32:s+=t[j];j+=1
            elif c in (1,2,3,9,11,12,14,15,16,17,18,21,22,23):j+=8
            else:j+=1
        if s:paras.append(s)
(root/'template_full_text.txt').write_text('\n'.join(paras),encoding='utf-8')
print('TEMPLATE FULL\n'+'\n'.join(paras))
hits=[]
for base in [Path('D:/Office 2024/HOffice130/Shared/TTF'),Path('C:/Windows/Fonts')]:
    for f in base.rglob('*'):
        if f.suffix.lower() not in ('.ttf','.otf','.ttc'):continue
        try:
            name=ImageFont.truetype(str(f),12).getname()
            if any(k in ' '.join(name).lower() for k in ('신명','중고','shin','sinm','jung','joong')):hits.append(dict(path=str(f),name=name))
        except Exception:pass
print('FONT HITS',json.dumps(hits,ensure_ascii=False))
for name in ['HCHGSMJ.HFT','HCHGJGT.HFT']:
    f=Path('D:/Office 2024/HOffice130/Shared/Fonts')/name
    data=f.read_bytes()[:256]
    print(name,data[:100],data.decode('cp949',errors='ignore')[:140])
(root/'font_inventory.json').write_text(json.dumps(dict(template_fonts=fonts,ttf_hits=hits),ensure_ascii=False,indent=2),encoding='utf-8')
