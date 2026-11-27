"""Bounded search for contrast cases; titles and AI screens never become labels."""
import argparse
from pathlib import Path
import subprocess

from heel_youtube_search_v37 import command, FIELDS
from heel_setup_geometry_probe_v1 import read, sha, write

QUERIES = ('straight ankle lock bjj technique', 'kneebar sweep BattleBeetle',
           'side control escape BattleBeetle')


def search(root,out):
    out.mkdir(parents=True,exist_ok=True)
    available=set()
    for p in (root/'data').rglob('metadata.json'):
        try:
            meta=read(p)
            if meta.get('id') and (p.parent/'source.mp4').exists(): available.add(meta['id'])
        except (ValueError,OSError): pass
    found={}; errors=[]
    for index,q in enumerate(QUERIES):
        path=out/('search_'+str(index)+'.json')
        if not path.exists():
            raw=command(root,'--flat-playlist','--dump-single-json','ytsearch8:'+q)
            write(path,dict(query=q,entries=[{k:e.get(k) for k in FIELDS} for e in raw['entries']],
                            search_date='2026-10-07',metadata_only=True))
        for e in read(path)['entries']:
            if e.get('id') and e.get('duration') and 6<=e['duration']<=180 and e['id'] not in available:
                found.setdefault(e['id'],e)
        print(dict(query_completed=q,new_short_candidates=len(found)),flush=True)
    rows=[]; folder=out/'metadata'; folder.mkdir(exist_ok=True)
    for ident in list(found)[:16]:
        path=folder/(ident+'.json'); error=folder/(ident+'_error.json')
        if error.exists(): errors.append(read(error)); continue
        if not path.exists():
            try:
                raw=command(root,'--skip-download','--dump-single-json','https://www.youtube.com/watch?v='+ident)
                write(path,{k:raw.get(k) for k in FIELDS})
            except (ValueError,subprocess.TimeoutExpired) as e:
                row=dict(id=ident,error=str(e),downloaded=False); write(error,row); errors.append(row); continue
        meta=read(path)
        if meta['id']!=ident: raise ValueError('Public metadata identity mismatch')
        cc='creative commons' in (meta.get('license') or '').lower()
        rows.append(dict(meta,cc_signal=cc,metadata_sha256=sha(path),human_truth=False,
            source_group='pending_visual_audit',downloaded=False,optimizer_steps=0,
            status='contrast_scene_candidate' if cc else 'reference_only_no_training_download'))
        print(dict(candidate=ident,channel=meta['channel'],cc_signal=cc),flush=True)
    write(out/'inventory.json',dict(schema='heel-contrast-search-v41',queries=list(QUERIES),
        sources=rows,errors=errors,cc_candidates=sum(r['cc_signal'] for r in rows),
        title_is_ground_truth=False,new_human_labels=0,optimizer_steps=0,
        existing_local_source_count=len(available),no_login=True,no_access_bypass=True,
        code_sha256=sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True); a=p.parse_args(); search(a.root,a.output)
