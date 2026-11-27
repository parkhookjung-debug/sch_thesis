"""Broad new YouTube discovery and bounded CC-signaled source intake; no training labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from urllib.parse import urlencode

from heel_setup_geometry_probe_v1 import read, sha, write
import heel_source_search_v49 as old

QUERIES = [
 ('heel_match','Eoghan O Flanagan heel hook full match'),
 ('heel_match','Ethan Crelinsten heel hook match'),
 ('heel_match','Oliver Taza heel hook full match'),
 ('heel_match','Ash Williams heel hook match Polaris'),
 ('heel_match','Taylor Pearman heel hook match'),
 ('heel_match','Kenta Iwamoto heel hook match'),
 ('heel_match','Junny Ocasio heel hook match'),
 ('heel_match','Dante Leon heel hook match'),
 ('heel_match','ADCC trials heel hook women full match'),
 ('heel_match','Polaris female heel hook full match'),
 ('heel_match','GrappleFest heel hook full match'),
 ('heel_match','BJJ heel hook submission match 2025 2026'),
 ('heel_technique','Robert Degle inside heel hook mechanics'),
 ('heel_technique','Jason Rau heel hook leg lock technique'),
 ('heel_technique','Chris Paines heel hook defense partner'),
 ('heel_technique','Lachlan Giles heel hook knee line escape'),
 ('heel_technique','Degen BJJ outside heel hook'),
 ('heel_technique','Brian Glick heel hook partner'),
 ('heel_technique','Jordan Teaches Jiu Jitsu heel hook'),
 ('heel_technique','Jon Thomas heel hook technique'),
 ('heel_technique','Less Impressed More Involved heel hook drill'),
 ('heel_technique','Inside heel hook finishing grip release BJJ partner'),
 ('heel_technique','Outside heel hook heel slip escape BJJ'),
 ('heel_technique','Heel hook defense hand fighting BJJ demonstration'),
 ('entanglement','BJJ outside ashi garami transitions partner'),
 ('entanglement','BJJ cross ashi inside sankaku transitions drill'),
 ('entanglement','BJJ backside 50 50 position drill'),
 ('entanglement','BJJ 80 20 leg lock transitions'),
 ('entanglement','BJJ reverse ashi leg entanglement escape'),
 ('entanglement','BJJ saddle leg lock positional round'),
 ('entanglement','BJJ leg pummeling partner drill no gi'),
 ('entanglement','BJJ double trouble leg control drill'),
 ('sparring','BJJ leg lock positional sparring gym footage'),
 ('sparring','BJJ no gi rolling heel hooks fixed camera'),
 ('sparring','BJJ women no gi leg lock sparring'),
 ('sparring','BJJ leg lock rounds heel hook defense rolling'),
 ('sparring','BJJ nogi rolling small gym leg locks'),
 ('sparring','BJJ 50 50 positional sparring rounds'),
 ('control','BJJ no gi open guard passing sparring gym'),
 ('control','BJJ leg entanglement rolling without submission'),
 ('other_lock','BJJ straight ankle lock live sparring'),
 ('other_lock','BJJ kneebar toe hold positional sparring'),
 ('heel_technique','주짓수 힐훅 잡기 탈출 노기'),
 ('sparring','주짓수 하체 관절기 노기 스파링 힐훅'),
 ('heel_technique','jiu jitsu chave de calcanhar heel hook tecnica'),
 ('sparring','jiu jitsu treino no gi heel hook rola'),
 ('heel_technique','gancho de talon heel hook jiu jitsu tecnica'),
 ('heel_match','jiu jitsu finalizacao heel hook luta completa'),
]
CC_QUERIES = [
 ('heel_technique','heel hook technique partner jiu jitsu'),
 ('heel_technique','inside heel hook escape jiu jitsu'),
 ('heel_technique','outside heel hook leg lock'),
 ('entanglement','saddle leg entanglement jiu jitsu'),
 ('entanglement','backside 50 50 jiu jitsu'),
 ('sparring','leg lock positional sparring'),
 ('other_lock','straight ankle lock live sparring'),
 ('heel_match','heel hook submission competition'),
]
LIMIT = 40
METADATA_LIMIT = 64
DOWNLOAD_LIMIT = 24
FILE_LIMIT = 120*1024*1024
TOTAL_LIMIT = 1024*1024*1024


def topic_eligible(row):
    title = str(row.get('title') or '').casefold()
    if not old.eligible(row): return False
    if any(w in title for w in ('podcast','interview','gameplay','ufc','mma','compilation','highlight','solo drill','robot','self defense','street fight')):
        return False
    return True


def merge(rows, entry, category, query, cc, known, local):
    ident = entry.get('id')
    if not old.VIDEO_ID.fullmatch(str(ident or '')): return
    if ident not in rows:
        rows[ident] = dict(entry, id=ident, webpage_url='https://www.youtube.com/watch?v='+ident,
            query_strata=[], queries=[], cc_filter_hit=False, previously_discovered=ident in known,
            prior_local_file=ident in local, scene_verified=False, two_athletes_verified=False,
            single_camera_verified=False, original_session_verified=False,
            split='unassigned', human_truth=False, used_for_training=False)
    row = rows[ident]
    if category not in row['query_strata']: row['query_strata'].append(category)
    if query not in row['queries']: row['queries'].append(query)
    row['cc_filter_hit'] |= cc


def metadata_choices(rows):
    usable = [r for r in rows if not r['previously_discovered'] and topic_eligible(r)]
    categories = list(dict.fromkeys(c for c,_ in QUERIES))
    chosen=[]; used=set(); channels=Counter()
    for cc_only, budget in ((True,40),(False,METADATA_LIMIT)):
        for cap in (1,2,3):
            for _ in range(budget):
                changed=False
                for category in categories:
                    for r in usable:
                        publisher=r.get('channel_id') or r.get('channel') or 'unknown:'+r['id']
                        if r['id'] in used or category not in r['query_strata'] or channels[publisher]>=cap:
                            continue
                        if cc_only and not r['cc_filter_hit']: continue
                        chosen.append(r['id']); used.add(r['id']); channels[publisher]+=1; changed=True
                        break
                    if len(chosen)>=budget: break
                if not changed or len(chosen)>=budget: break
            if len(chosen)>=budget: break
    return chosen[:METADATA_LIMIT]


def known_snapshot(root, stage, out):
    known=set(); local=set(); evidence={}
    names={'metadata.json','sources.json','inventory.json','source_manifest.json','discovery.json','local_sources_D.json'}
    for base in (root/'data', stage/'output'):
        for p in base.rglob('*.json'):
            if p.name not in names or out.resolve() in p.resolve().parents: continue
            try: info=read(p)
            except (ValueError,OSError): continue
            identifiers=old.ids_in(info)
            if p.name=='metadata.json' and isinstance(info,dict) and old.VIDEO_ID.fullmatch(str(info.get('id',''))):
                identifiers.add(info['id'])
                if any(p.parent.glob('*.mp4')): local.add(info['id'])
            if identifiers:
                known.update(identifiers); evidence[str(p.resolve())]=sha(p)
            if isinstance(info,dict):
                for r in info.get('sources',[]) if isinstance(info.get('sources'),list) else []:
                    if isinstance(r,dict):
                        path=r.get('local_source')
                        ident=r.get('video_id')
                        if path and old.VIDEO_ID.fullmatch(str(ident or '')) and Path(path).is_file():
                            local.add(ident)
    manual=('msa-iDEgKUs','goucySLD3Os','7oqDK4kk4-I','Ob6Jm8cmB_Q','hC6CdluNUy8','vghk73Trxtk')
    known.update(manual)
    return known,local,evidence


def prepare(root,out):
    if (out/'plan.json').exists(): return check(out)
    out.mkdir(parents=True,exist_ok=True)
    for name in ('search','metadata','sources'): (out/name).mkdir(exist_ok=True)
    known,local,inventory=known_snapshot(root,Path(__file__).resolve().parent,out)
    v71=read(Path(__file__).with_name('heel_research_evidence_v71.json'))
    protected={str(Path(v71['source_directory'])/n):h for n,h in v71['source_sha256'].items()}
    v72=Path(v71['source_directory']).parent/'heel_pose_refiner_v72'
    for n in ('results.json','result_receipt.json','training/state_240.pt'):
        protected[str(v72/n)]=sha(v72/n)
    for p in (root/'data/annotations').rglob('*.json'): protected[str(p.resolve())]=sha(p)
    write(out/'plan.json',dict(schema='heel-youtube-bulk-v73', research_topic='RTMW lower-joint accuracy and analysis feasibility by occlusion',
        queries=QUERIES,cc_queries=CC_QUERIES,results_per_query=LIMIT,metadata_budget=METADATA_LIMIT,
        download_budget=DOWNLOAD_LIMIT,max_file_bytes=FILE_LIMIT,max_total_bytes=TOTAL_LIMIT,
        known_ids=sorted(known),local_ids=sorted(local),prior_inventory_hashes=inventory,protected=protected,
        code_sha256=sha(Path(old.__file__)),bulk_code_sha256=sha(Path(__file__)),
        created_utc=datetime.now(timezone.utc).isoformat(),no_login=True,no_access_bypass=True,
        filters_and_titles_are_not_labels=True,independent_test_groups_verified=0,optimizer_steps=0))
    print(dict(prepared=True,queries=len(QUERIES)+len(CC_QUERIES),known_ids=len(known),local_ids=len(local)),flush=True)


def check(out):
    p=old.verify(out)
    if p['bulk_code_sha256']!=sha(Path(__file__)):
        raise ValueError('Frozen bulk code changed')
    for path,h in p['prior_inventory_hashes'].items():
        if sha(Path(path))!=h: raise ValueError('Prior candidate inventory changed')
    return p


def search(root,out):
    plan=check(out); known=set(plan['known_ids']); local=set(plan['local_ids']); rows={}
    tasks=[(c,q,False) for c,q in QUERIES]+[(c,q,True) for c,q in CC_QUERIES]
    for index,(category,query,cc) in enumerate(tasks):
        p=out/'search'/f'{index:02d}.json'; error=p.with_name(f'{index:02d}_error.json')
        if not p.exists() and not error.exists():
            try:
                target=('https://www.youtube.com/results?'+urlencode(dict(search_query=query,sp='EgIwAQ=='))) if cc else 'ytsearch'+str(LIMIT)+':'+query
                raw=old.command(root,'--flat-playlist','--playlist-end',str(LIMIT),'--dump-single-json',target)
                entries=[{k:e.get(k) for k in old.FIELDS} for e in raw.get('entries',[]) if isinstance(e,dict)]
                write(p,dict(category=category,query=query,cc_filter=cc,entries=entries,observed_utc=datetime.now(timezone.utc).isoformat()))
            except (ValueError,subprocess.TimeoutExpired) as e:
                write(error,dict(query=query,error=str(e),no_access_bypass=True))
        if p.exists():
            for entry in read(p)['entries']: merge(rows,entry,category,query,cc,known,local)
        print(dict(query=index+1,total=len(tasks),unique=len(rows),new=sum(not r['previously_discovered'] for r in rows.values()),success=p.exists()),flush=True)
    candidates=list(rows.values())
    write(out/'discovery.json',dict(candidates=candidates,metadata_selection=metadata_choices(candidates),
        query_successes=sum((out/'search'/f'{i:02d}.json').exists() for i in range(len(tasks))),
        query_total=len(tasks),raw_hits=sum(len(read(p)['entries']) for p in (out/'search').glob('*.json') if not p.name.endswith('_error.json')),
        scene_verified=0,independent_source_groups_verified=0,title_is_truth=False))
    check(out)


def acquire(root,out):
    plan=check(out); channels=Counter(); attempts=0; files=0; total=0
    candidates=read(out/'discovery.json')['candidates']
    for row in candidates:
        ident=row['id']; m=out/'metadata'/(ident+'.json')
        if not m.exists() or row['previously_discovered'] or row['prior_local_file']: continue
        meta=read(m); publisher=meta.get('channel_id')
        if not meta.get('cc_signal') or not topic_eligible(meta) or not publisher or channels[publisher]>=2: continue
        if attempts>=DOWNLOAD_LIMIT or total+FILE_LIMIT>TOTAL_LIMIT: break
        attempts+=1; channels[publisher]+=1
        folder=out/'sources'/ident; folder.mkdir(exist_ok=True)
        receipt=folder/'receipt.json'; error=folder/'error.json'; source=folder/'source.mp4'
        if receipt.exists():
            r=read(receipt)
            if sha(source)!=r['source_sha256']: raise ValueError('Acquired video changed')
            total+=source.stat().st_size; files+=1; continue
        if error.exists(): continue
        try:
            raw=old.command(root,'--no-progress','--no-overwrites','--max-filesize','120M','--fragment-retries','0',
                '-f','bestvideo[vcodec^=avc1][height<=1080][width<=1920]/bestvideo[ext=mp4][height<=1080][width<=1920]/best[ext=mp4][height<=1080][width<=1920]',
                '-o',source,'--print-json','https://www.youtube.com/watch?v='+ident,timeout=300)
            if raw['id']!=ident or raw.get('channel_id')!=publisher or raw.get('license')!=meta.get('license'):
                raise ValueError('Publisher/license changed')
            if not source.is_file() or not 0<source.stat().st_size<=FILE_LIMIT:
                raise ValueError('Absent or oversized download')
            probe=subprocess.run([str(root/'tools/ffmpeg/bin/ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(source)],capture_output=True,text=True,timeout=60)
            if probe.returncode: raise ValueError('File probe failed')
            import json
            streams=json.loads(probe.stdout)
            videos=[v for v in streams['streams'] if v['codec_type']=='video']
            if len(videos)!=1 or not 1<=float(streams['format']['duration'])<=1205: raise ValueError('Invalid source duration/stream')
            if videos[0]['width']>1920 or videos[0]['height']>1080: raise ValueError('Source size bound exceeded')
            write(folder/'probe.json',streams); write(folder/'metadata.json',{k:raw.get(k) for k in old.FIELDS})
            write(receipt,dict(video_id=ident,source_sha256=sha(source),bytes=source.stat().st_size,
                source_url='https://www.youtube.com/watch?v='+ident,license_signal=meta['license'],channel=meta['channel'],
                metadata_sha256=sha(folder/'metadata.json'),probe_sha256=sha(folder/'probe.json'),
                audio_available=any(v['codec_type']=='audio' for v in streams['streams']),
                single_camera_verified=False,two_athletes_verified=False,heel_hook_verified=False,
                human_truth=False,used_for_training=False,public_redistribution_cleared=False,no_access_bypass=True))
            total+=source.stat().st_size; files+=1
            print(dict(downloaded=ident,files=files,bytes_total=total,channel=meta['channel']),flush=True)
        except (ValueError,KeyError,subprocess.TimeoutExpired) as e:
            write(error,dict(video_id=ident,error=str(e),partial_file_may_exist=source.exists(),used_for_training=False,no_access_bypass=True))
            print(dict(download_failed=ident),flush=True)
    check(out); print(dict(download_attempts=attempts,verified_files=files,bytes=total),flush=True)


def clean(value):
    return str(value or '').replace('|','/').replace('[','(').replace(']',')').replace('\n',' ').replace('<','(').replace('>',')')


def finalize(out):
    plan=check(out); discovery=read(out/'discovery.json'); rows=[]
    for entry in discovery['candidates']:
        r=dict(entry); path=out/'metadata'/(r['id']+'.json'); folder=out/'sources'/r['id']
        r.update(metadata_verified=path.exists(),cc_signal=False,local_source=None)
        if path.exists():
            meta=read(path); r.update({k:meta.get(k) for k in old.FIELDS}); r['cc_signal']=meta['cc_signal']
        r['title_screen_eligible']=topic_eligible(r)
        if (folder/'receipt.json').exists():
            receipt=read(folder/'receipt.json')
            if sha(folder/'source.mp4')!=receipt['source_sha256']: raise ValueError('Source changed')
            r['local_source']=str((folder/'source.mp4').resolve()); r['source_sha256']=receipt['source_sha256']
        rows.append(r)
    fresh=[r for r in rows if not r['previously_discovered']]
    useful=[r for r in fresh if r['title_screen_eligible']]
    counts=dict(search_queries=discovery['query_total'],search_successes=discovery['query_successes'],raw_search_hits=discovery['raw_hits'],
        unique_video_ids=len(rows),previously_known_ids=len(rows)-len(fresh),new_video_ids=len(fresh),
        title_screen_eligible_new_ids=len(useful),new_publisher_ids=len({r['channel_id'] for r in fresh if r.get('channel_id')}),
        fresh_metadata_verified=sum(r['metadata_verified'] for r in fresh),new_CC_signals=sum(r['cc_signal'] for r in fresh),
        new_source_files=sum(bool(r['local_source']) for r in fresh),new_source_bytes=sum(Path(r['local_source']).stat().st_size for r in fresh if r['local_source']),
        scene_verified=0,independent_original_groups_verified=0,human_labels=0,training_steps=0)
    priority=[]; publishers=Counter()
    ordered=sorted(useful,key=lambda r:(not bool(r['local_source']),not r['metadata_verified'],not r['cc_signal'],r['id']))
    for cap in (1,2,3):
        for _ in range(60):
            changed=False
            for category in dict.fromkeys(c for c,_ in QUERIES):
                for r in ordered:
                    publisher=r.get('channel_id') or r.get('channel') or r['id']
                    if r['id'] in priority or category not in r['query_strata'] or publishers[publisher]>=cap: continue
                    priority.append(r['id']); publishers[publisher]+=1; changed=True
                    break
                if len(priority)>=60: break
            if not changed or len(priority)>=60: break
        if len(priority)>=60: break
    write(out/'inventory.json',dict(schema='heel-youtube-bulk-inventory-v73',summary=counts,candidates=rows,priority_ids=priority,
        plan_sha256=sha(out/'plan.json'),title_is_truth=False,splits_assigned=False))
    header=['# RTMW 하체 관절 분석용 새 유튜브 영상 후보 v73','',
        '연구 주제: 단일 카메라 주짓수 힐훅 영상의 가림 수준별 RTMW 관절 정확도와 분석 가능성.','',
        '## 이번 수집 집계','']+[f'- {k}: {v}' for k,v in counts.items()]
    header += ['', '영상 ID가 새로운 것과 독립 촬영 원본인 것은 다르다. 같은 경기·선수·체육관·리플레이 중복은 아직 검토 전이다.',
        '검색 제목·범주는 힐훅 정답, 가림 수준, 단일 카메라, 정확히 두 선수라는 인증이 아니다.',
        '일반 라이선스/미확인 영상은 링크로 보관한다. CC 표시도 게시자의 실제 권리와 출처 표기는 별도 확인 사항이다.',
        '검토 전 학습/평가 분할은 확정하지 않았고 기존 답지·모델을 변경하지 않았다.','',
        '[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)','']
    def table(selected):
        result=['| 번호 | 영상 | 채널 | 초 | 검색 범주 | 상세 조회 | 파일 |',
                '| --- | --- | --- | ---: | --- | --- | --- |']
        for i,r in enumerate(selected,1):
            status='CC signal' if r['cc_signal'] else 'standard/unknown' if r['metadata_verified'] else 'pending'
            result.append(f"| {i} | [{clean(r.get('title') or r['id'])}](https://www.youtube.com/watch?v={r['id']}) | {clean(r.get('channel'))} | {r.get('duration')} | {', '.join(r['query_strata'])} | {status} | {'acquired' if r['local_source'] else 'link only'} |")
        return result
    selected=[next(r for r in useful if r['id']==ident) for ident in priority]
    for name,lines in (('report.md',header+['## 우선 검토 60개 이하','']+table(selected)),
                        ('all_new_candidates.md',header+['## 기존 목록과 다른 전체 링크','']+table(fresh))):
        path=out/name; raw=('\n'.join(lines)+'\n').encode('utf-8')
        if path.exists() and path.read_bytes()!=raw: raise ValueError('Sealed catalog changed')
        if not path.exists(): path.write_bytes(raw)
    write(out/'catalog_receipt.json',dict(files={n:sha(out/n) for n in ('inventory.json','report.md','all_new_candidates.md')},
        summary=counts,used_for_training=False))
    print(counts,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('D:/Assign/JIUJITSU'))
    p.add_argument('--output',type=Path,required=True); p.add_argument('--action',required=True,choices=('prepare','search','metadata','acquire','finalize'))
    a=p.parse_args()
    if a.action=='prepare': prepare(a.root,a.output)
    elif a.action=='search': search(a.root,a.output)
    elif a.action=='metadata': check(a.output); old.metadata(a.root,a.output); check(a.output)
    elif a.action=='acquire': acquire(a.root,a.output)
    else: finalize(a.output)
