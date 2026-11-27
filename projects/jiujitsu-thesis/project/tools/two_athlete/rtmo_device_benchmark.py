"""Isolated-runtime CPU/DirectML ABBA probe; fixed weights/inputs, no camera access."""
import argparse
import gc
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from recovery_probe import read, digest, atomic_json
from environment_pose_probe import read_image, RTMO_SHA, verify_vendor
from rtmo_probe import decode, VENDOR_COMMIT


def run(a):
    sys.path.insert(0, str(a.runtime.resolve()))
    import onnxruntime as ort
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        raise ValueError('Isolated DirectML runtime not loaded')
    common = a.root/'data/derived/two_athlete'
    source = common/'upper_sequence_frames_v1/sequence_plan.json'
    plan = read(source)
    tasks = [c['observations'][i]['task'] for c in plan['clips'] for i in (0,4,8,12,16,20)]
    vendor = common/'vendor/rtmlib'
    modelpath = common/'models/rtmo_l_body7_640/end2end.onnx'
    verify_vendor(vendor,VENDOR_COMMIT)
    assert digest(modelpath)==RTMO_SHA
    for t in tasks:
        assert digest(Path(t['image']))==t['image_sha256']
    contract = dict(code_sha256=digest(Path(__file__)), plan_sha256=digest(source), model_sha256=RTMO_SHA,
                    runtime_version=ort.__version__, runtime_path=str(Path(ort.__file__).resolve()),
                    runtime_binary_hashes={p.name:digest(p) for p in (a.runtime/'onnxruntime/capi').glob('*') if p.suffix in ('.dll','.pyd')},
                    vendor_commit=VENDOR_COMMIT, order=['cpu','dml0','dml0','cpu'], tasks=tasks,
                    note='DirectML device_id 0; hardware identity not established from adapter index')
    a.output.mkdir(parents=True,exist_ok=True)
    cp=a.output/'checkpoint.json'
    if cp.exists():
        state=read(cp)
        if state['contract']!=contract:raise ValueError('Changed benchmark contract')
        for n,h in state['files'].items():
            if digest(a.output/n)!=h:raise ValueError('Changed artifact')
        if state['status']=='complete':
            print('Completed device benchmark verified; no inference.');return
    else:
        if any(a.output.iterdir()):raise ValueError('Nonempty output')
        shutil.copyfile(__file__,a.output/Path(__file__).name)
        state=dict(contract=contract,completed=[],files={Path(__file__).name:digest(a.output/Path(__file__).name)},status='in_progress')
        atomic_json(cp,state)
    sys.path.insert(0,str(vendor))
    from rtmlib import RTMO
    from rtmlib.tools.object_detection.post_processings import multiclass_nms
    images=[read_image(t['image']) for t in tasks]
    model=RTMO(str(modelpath),model_input_size=(640,640),backend='onnxruntime',device='cpu')
    for block,mode in enumerate(contract['order']):
        if block in state['completed']:continue
        del model.session
        gc.collect()
        options=ort.SessionOptions()
        options.enable_mem_pattern=False
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        provider=['CPUExecutionProvider'] if mode=='cpu' else [('DmlExecutionProvider',{'device_id':'0'}),'CPUExecutionProvider']
        model.session=ort.InferenceSession(str(modelpath),sess_options=options,providers=provider)
        if mode!='cpu' and model.session.get_providers()[0]!='DmlExecutionProvider':raise ValueError('GPU provider failed')
        for _ in range(3):
            x,_=model.preprocess(images[0]);model.inference(x)
        rows=[]
        for i,frame in enumerate(images):
            start=time.perf_counter()
            x,ratio=model.preprocess(frame);raw=model.inference(x)
            candidates=decode(raw,ratio,[0,0],multiclass_nms)
            elapsed=time.perf_counter()-start
            rows.append(dict(index=i,elapsed_s=elapsed,candidates=candidates))
            n=f'b{block}_{i:02d}.npz';np.savez_compressed(a.output/n,dets=raw[0],poses=raw[1]);state['files'][n]=digest(a.output/n)
        n=f'block_{block}.json'
        atomic_json(a.output/n,dict(mode=mode,providers=model.session.get_providers(),rows=rows))
        state['files'][n]=digest(a.output/n);state['completed'].append(block);atomic_json(cp,state)
        print(mode,'median_ms',float(np.median([r['elapsed_s'] for r in rows])*1000),flush=True)
    stats={}
    for mode in ('cpu','dml0'):
        values=[r['elapsed_s'] for b,m in enumerate(contract['order']) if m==mode for r in read(a.output/f'block_{b}.json')['rows']]
        stats[mode]=dict(n=len(values),median_ms=float(np.median(values)*1000),p95_ms=float(np.percentile(values,95)*1000),mean_ms=float(np.mean(values)*1000))
    baseline=read(a.output/'block_0.json')['rows'];checks=[]
    for b in (1,2,3):
        other=read(a.output/f'block_{b}.json')['rows']
        for i,(left,right) in enumerate(zip(baseline,other)):
            same=len(left['candidates'])==len(right['candidates'])
            delta=None
            if same and left['candidates']:
                delta=max(float(np.max(np.abs(np.asarray(x['raw_xy'])-np.asarray(y['raw_xy'])))) for x,y in zip(left['candidates'],right['candidates']))
            checks.append(dict(block=b,index=i,same_candidate_count=same,ordered_coordinate_max_difference_px=delta))
    atomic_json(a.output/'summary.json',dict(stats=stats,checks=checks,timed_forwards=96,warmup_forwards=12,
                 scope='preprocess + synchronous forward + decode only; no camera/queue/tracking/warning/display',
                 full_gpu_node_placement_verified=False,accuracy=None))
    state['files']['summary.json']=digest(a.output/'summary.json');state['status']='complete';atomic_json(cp,state)
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','runtime','output'):p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())
