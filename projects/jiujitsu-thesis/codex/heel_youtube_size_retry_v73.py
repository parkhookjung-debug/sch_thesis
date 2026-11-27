"""One smaller-format retry for size-skipped public CC videos, never HTTP-403 retries."""
import argparse
import json
from pathlib import Path
import subprocess
from heel_setup_geometry_probe_v1 import read,sha,write
from heel_youtube_relevance_v73 import check
from heel_youtube_bulk_v73 import FILE_LIMIT,TOTAL_LIMIT,old


def run(source,out,root):
    check(source,out)
    total=sum(read(p)['bytes'] for p in (out/'sources').glob('*/receipt.json'))
    attempts=0;successes=0;records=[]
    for error in sorted((out/'sources').glob('*/error.json')):
        previous=read(error);folder=error.parent;ident=previous['video_id']
        video=folder/'source.mp4';receipt=folder/'receipt.json';retry=folder/'size_retry.json'
        if previous['error']!='Absent or oversized download' or video.exists() or receipt.exists():continue
        if attempts>=12 or total+FILE_LIMIT>TOTAL_LIMIT:break
        meta=read(out/'metadata'/(ident+'.json'))
        if not meta.get('cc_signal'):raise ValueError('CC signal missing')
        if retry.exists():continue
        attempts+=1
        try:
            raw=old.command(root,'--no-progress','--no-overwrites','--max-filesize','120M','--fragment-retries','0',
                '-f','bestvideo[vcodec^=avc1][height<=720][width<=1280]/bestvideo[ext=mp4][height<=720][width<=1280]/best[ext=mp4][height<=720][width<=1280]',
                '-o',video,'--print-json','https://www.youtube.com/watch?v='+ident,timeout=300)
            if raw['id']!=ident or raw.get('channel_id')!=meta.get('channel_id') or raw.get('license')!=meta.get('license'):
                raise ValueError('Publisher/license changed')
            if not video.is_file() or not 0<video.stat().st_size<=FILE_LIMIT:raise ValueError('Smaller source absent or oversized')
            p=subprocess.run([str(root/'tools/ffmpeg/bin/ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(video)],capture_output=True,text=True,timeout=60)
            if p.returncode:raise ValueError('Probe failed')
            probe=json.loads(p.stdout);streams=[s for s in probe['streams'] if s['codec_type']=='video']
            if len(streams)!=1 or streams[0]['height']>720 or streams[0]['width']>1280 or not 1<=float(probe['format']['duration'])<=1205:
                raise ValueError('Smaller stream contract failed')
            write(folder/'metadata.json',{k:raw.get(k) for k in old.FIELDS});write(folder/'probe.json',probe)
            write(receipt,dict(video_id=ident,source_sha256=sha(video),bytes=video.stat().st_size,
                source_url='https://www.youtube.com/watch?v='+ident,license_signal=meta['license'],channel=meta['channel'],
                metadata_sha256=sha(folder/'metadata.json'),probe_sha256=sha(folder/'probe.json'),
                audio_available=any(s['codec_type']=='audio' for s in probe['streams']),
                single_camera_verified=False,two_athletes_verified=False,heel_hook_verified=False,human_truth=False,
                used_for_training=False,public_redistribution_cleared=False,no_access_bypass=True,
                smaller_format_retry=True,original_error_sha256=sha(error)))
            total+=video.stat().st_size;successes+=1
            record=dict(video_id=ident,success=True,original_error_sha256=sha(error),source_sha256=sha(video))
        except (ValueError,KeyError,subprocess.TimeoutExpired) as e:
            record=dict(video_id=ident,success=False,error=str(e),original_error_sha256=sha(error),no_access_bypass=True)
        write(retry,record);records.append(record)
        print(dict(size_retry=ident,success=record['success'],new_successes=successes,total_bytes=total),flush=True)
    check(source,out)
    write(out/'size_retry_receipt.json',dict(records=records,attempts_this_run=attempts,new_sources_this_run=successes,
        cap_bytes=TOTAL_LIMIT,total_verified_bytes=total,code_sha256=sha(Path(__file__)),
        HTTP403_retried=False,original_errors_preserved=True,optimizer_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.source,a.output,Path('D:/Assign/JIUJITSU'))
