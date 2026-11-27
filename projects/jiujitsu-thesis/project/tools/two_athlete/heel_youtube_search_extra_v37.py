"""Bounded public metadata search. Titles are candidates, never motion labels."""
import argparse
import json
from pathlib import Path
import subprocess

from heel_setup_geometry_probe_v1 import read,sha,write

QUERIES=('heel hook DanTheWolfman','heel hook BattleBeetle','straight ankle lock Cobrinha')
FIELDS=('id','title','channel','channel_id','duration','license','webpage_url','upload_date')


def command(root,*args):
    result=subprocess.run([str(root/'.venv/Scripts/python.exe'),'-B','-m','yt_dlp',
        '--ignore-config','--no-playlist','--socket-timeout','20','--retries','1',
        '--js-runtimes','node:D:/node.exe',*args],capture_output=True,text=True,
        encoding='utf-8',errors='replace',timeout=120)
    if result.returncode:raise ValueError(result.stderr[-600:])
    return json.loads(result.stdout)


def search(root,output):
    output.mkdir(parents=True,exist_ok=True);discovered={}
    known=set()
    for p in (root/'data').rglob('metadata.json'):
        try:
            info=read(p)
            if info.get('id'):known.add(info['id'])
        except (ValueError,OSError):pass
    for index,q in enumerate(QUERIES):
        path=output/('search_'+str(index)+'.json')
        if not path.exists():
            raw=command(root,'--flat-playlist','--dump-single-json','ytsearch8:'+q)
            write(path,dict(query=q,entries=[{k:e.get(k) for k in FIELDS} for e in raw['entries']],
                metadata_only=True,search_date='2026-10-07'))
        for entry in read(path)['entries']:
            if entry['id'] not in known and entry.get('duration') and entry['duration']<=360:
                discovered.setdefault(entry['id'],entry)
    rows=[]
    for ident,entry in list(discovered.items())[:14]:
        path=output/'metadata'/(ident+'.json');path.parent.mkdir(exist_ok=True)
        if not path.exists():
            try:
                raw=command(root,'--skip-download','--dump-single-json','https://www.youtube.com/watch?v='+ident)
                write(path,{k:raw.get(k) for k in FIELDS})
            except (ValueError,subprocess.TimeoutExpired) as e:
                write(output/'metadata'/(ident+'_error.json'),dict(id=ident,error=str(e),status='not_downloaded'))
                continue
        meta=read(path)
        if meta['id']!=ident:raise ValueError('Metadata ID differs')
        cc='creative commons' in (meta.get('license') or '').lower()
        rows.append(dict(meta,new_to_local_inventory=True,cc_signal=cc,metadata_sha256=sha(path),
            local_source_available=False,human_truth=False,used_for_training=False,
            source_group_status='pending_visual_session_audit',clinical_label=False,
            status='CC_candidate_pending_scene_check' if cc else 'reference_only_no_training_download'))
        print(dict(id=ident,channel=meta['channel'],cc_signal=cc),flush=True)
    write(output/'inventory.json',dict(schema='heel-youtube-search-v37',queries=list(QUERIES),
        known_video_count=len(known),candidates=rows,cc_candidates=sum(r['cc_signal'] for r in rows),
        downloaded_sources=0,new_supervised_labels=0,new_video_optimizer_steps=0,
        no_login=True,no_access_bypass=True,title_is_ground_truth=False,code_sha256=sha(Path(__file__))))
    print(dict(searched_candidates=len(rows),cc_candidates=sum(r['cc_signal'] for r in rows)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();search(a.root,a.output)
