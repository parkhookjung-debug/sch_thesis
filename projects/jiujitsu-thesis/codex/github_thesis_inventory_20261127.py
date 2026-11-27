from pathlib import Path
from collections import Counter,defaultdict
import datetime,json,os,re,sys
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).parent;TMP=ROOT/'tmp/github_publish_20261127';TMP.mkdir(parents=True,exist_ok=True)
SKIP={'.git','__pycache__','node_modules','Ultralytics','vendor_ext','raw','external','.pytest_cache','.mypy_cache','.ruff_cache','checkpoints','weights'}
TEXT={'.py','.md','.txt','.json','.jsonl','.csv','.tsv','.yaml','.yml','.toml','.ini','.cfg','.ps1','.bat','.sh','.js','.cjs','.mjs','.html','.css','.tex','.bib','.ipynb','.xml','.rst','.lock','.sql'}
DOC={'.pdf','.hwp','.hwpx','.docx','.png','.jpg','.jpeg','.svg','.pptx','.xlsx'}
rows=[];skipped=[]
for label,base in [('project',Path('D:/Assign/JIUJITSU')),('codex',ROOT)]:
 for here,dirs,files in os.walk(base):
  rel=Path(here).relative_to(base)
  dirs[:]=[d for d in dirs if d not in SKIP and not d.startswith('.venv') and not (label=='codex' and d in ('tmp','output','.codex','.agents'))]
  for name in files:
   p=Path(here)/name;suffix=p.suffix.lower();rp=p.relative_to(base)
   if name in ('AGENTS.md','CLAUDE.md'):print('INSTRUCTION',str(p))
   is_doc=label=='project' and rp.parts[0] in ('docs','reports','templates') and suffix in DOC
   if suffix in TEXT or is_doc or (label=='codex' and len(rp.parts)==1 and suffix in {'.png','.svg'}):
    size=p.stat().st_size
    rows.append({'root':label,'path':rp.as_posix(),'bytes':size,'mtime':datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat(),'kind':'text' if suffix in TEXT else 'document'})
(TMP/'source_inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
summary=defaultdict(lambda:[0,0])
for r in rows:
 key=r['root']+'/'+r['path'].split('/')[0];summary[key][0]+=1;summary[key][1]+=r['bytes']
print('SOURCE TOTAL',len(rows),sum(r['bytes'] for r in rows))
print('CATEGORIES',json.dumps(dict(sorted(summary.items(),key=lambda x:-x[1][1])[:35]),ensure_ascii=False))
print('LARGE',json.dumps(sorted(rows,key=lambda r:-r['bytes'])[:18],ensure_ascii=False))
# Read only local Claude session metadata and project-relevance signals.
claude=Path('C:/Users/parkh/.claude/projects');sessions=[]
for directory in claude.iterdir():
 if not directory.is_dir() or not ('JIUJITSU' in directory.name.upper() or 'SCRATCH' in directory.name.upper()):continue
 for file in directory.glob('*.jsonl'):
  counts=Counter();messages=0;matches=0;cwds=set();times=[];tools=Counter();writepaths=set()
  with file.open(encoding='utf-8',errors='replace') as f:
   for raw in f:
    try:d=json.loads(raw)
    except ValueError:continue
    counts[d.get('type','?')]+=1
    if d.get('cwd'):cwds.add(d['cwd'])
    if d.get('timestamp'):times.append(d['timestamp'])
    if re.search(r'JIUJITSU|주짓수|paper_template|paper_draft|paper_october',raw,re.I):matches+=1
    m=d.get('message',{})
    if not isinstance(m,dict):continue
    content=m.get('content',[])
    if isinstance(content,str):messages+=1;continue
    for c in content if isinstance(content,list) else []:
     if not isinstance(c,dict):continue
     if c.get('type')=='text':messages+=1
     if c.get('type')=='tool_use':
      tools[c.get('name','?')]+=1;inp=c.get('input',{})
      for k in ('file_path','path','notebook_path'):
       if isinstance(inp,dict) and isinstance(inp.get(k),str) and any(w in c.get('name','').lower() for w in ('write','edit','patch','save')):writepaths.add(inp[k])
  sessions.append({'file':str(file),'project_dir':directory.name,'bytes':file.stat().st_size,'records':dict(counts),'text_blocks':messages,'relevance_records':matches,'cwds':sorted(cwds),'first':min(times) if times else None,'last':max(times) if times else None,'tools':dict(tools),'written_paths':sorted(writepaths)})
(TMP/'claude_inventory.json').write_text(json.dumps(sessions,ensure_ascii=False,indent=2),encoding='utf-8')
print('CLAUDE',json.dumps([{k:r[k] for k in ('project_dir','bytes','text_blocks','relevance_records','first','last')} for r in sessions],ensure_ascii=False))
