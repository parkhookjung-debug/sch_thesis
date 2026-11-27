"""Development-only nonjoint diagnostics with explicit crop-coverage accounting."""
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import nonjoint_experiment_v1 as exp
from nonjoint_loss_v1 import ARMS,SETTINGS,loss
from ai_owner_model import candidate_peaks
from ai_owner_train import merged
from recovery_probe import atomic_json,read,digest


def eval_proposals(row,regions,api):
    if row['role']!='external_development':raise ValueError('Only development maps for diagnostic coverage')
    yy,xx=torch.meshgrid(torch.arange(96),torch.arange(72),indexing='ij')
    masks=[];coverage=[]
    for index,(x,y,r,kind) in enumerate(regions):
        patch=torch.zeros(2,2,96,72)
        for owner in range(2):
            tr=api[2].get_affine_transform(row['centers'][owner].numpy(),row['scales'][owner].numpy(),0,[288,384])
            center=api[2].affine_transform(np.array([x,y]),tr)/4
            included=bool(0<=center[0]<=71 and 0<=center[1]<=95)
            coverage.append(dict(region=index,owner_map=owner,in_crop=included))
            if not included:continue
            offset=api[2].affine_transform(np.array([x+r,y+r]),tr)/4-center
            rx,ry=np.maximum(np.abs(offset),1.)
            disk=(((xx-center[0])/rx).square()+((yy-center[1])/ry).square()<=1).float()
            patch[owner]=disk.expand(2,-1,-1)
        masks.append(patch)
    return torch.stack(masks).amax(0),coverage


def results(a):
    prov,_,annotation=exp.contract(a);doc=exp.prepared(a,prov)
    models={};api=None
    for arm in ARMS:models[arm],api=exp.loaded(a,arm)
    metrics={k:[] for k in ('frozen_grouped',*ARMS)};outputs={};diagnostics={k:[] for k in metrics};coverage={}
    packet=read(a.source/'packet.json')
    with torch.no_grad():
        for entry in doc['entries']:
            row=exp.data_row(a,entry);gpu=exp.previous.gpu_row(row);gpu['negative_mask']=row['negative_mask'].cuda()
            metrics['frozen_grouped'].append(loss(gpu['teacher_grouped'],gpu,'nonjoint')[1])
            for arm,m in models.items():metrics[arm].append(loss(m(row,False),gpu,arm)[1])
        for d in annotation['external_diagnostics']['regions']:
            i=d['index'];row=torch.load(a.cache/'cache'/f'eval_{i:03d}_0.pt',weights_only=True);flip=torch.load(a.cache/'cache'/f'eval_{i:03d}_1.pt',weights_only=True)
            if flip['role']!='external_development':raise ValueError('Wrong external flip role')
            maps={'frozen_grouped':merged(row['teacher_grouped'],flip['teacher_grouped'])}
            for arm,m in models.items():maps[arm]=merged(m(row,False),m(flip,False)).cpu()
            mask,coverage[i]=eval_proposals(row,d['regions'],api)
            if not mask.any():raise ValueError('No covered diagnostic region; do not manufacture a score')
            conditions={}
            for name,hm in maps.items():
                diagnostics[name].append(float((hm*mask).sum()/mask.sum()))
                conditions[name]=candidate_peaks(hm,row['centers'].numpy(),row['scales'].numpy(),api[2])
            task=packet['tasks'][i];outputs[i]=dict(index=i,clip=task['clip'],frame=task['frame'],conditions=conditions,
                diagnostic_crop_coverage=coverage[i],independent_accuracy=None,measurement_eligible=False,risk_warning=None)
    fit={k:{f:float(np.mean([m[f] for m in rows])) for f in ('partial_region_mse','weak_ownership_margin','negative_excess_mse','local_nonjoint_mean_score','positive_vs_nonjoint_margin')} for k,rows in metrics.items()}
    summary=dict(settings=SETTINGS,training_frames=14,training_fit_only=fit,
        raw_AI_nonjoint_regions=doc['raw_AI_negative_regions'],augmented_accepted_nonjoint_regions=doc['augmented_accepted_negative_regions'],
        augmented_overlap_rejected=doc['augmented_rejected_overlap_regions'],new_backbone_forwards=0,
        actual_optimizer_updates={a:80 for a in ARMS},external_AI_patch_mean_score={k:float(np.mean(v)) for k,v in diagnostics.items()},
        external_development_pairs=6,external_AI_diagnostics_not_ground_truth=True,
        external_region_owner_map_projections=24,external_in_crop_projections=sum(c['in_crop'] for cs in coverage.values() for c in cs),
        outside_crop_projections_skipped_not_clamped=True,
        independent_accuracy=None,default_pipeline_changed=False,clinical_angles=None,risk_warning=None,
        note='Uncalibrated local head-map scores, not recognition accuracy; diagnostic regions never optimize')
    return prov,summary,outputs


def report(a):
    prov,summary,outputs=results(a);packet=read(a.source/'packet.json')
    for i,doc in outputs.items():
        atomic_json(a.output/f'external_{i:03d}.json',doc)
        exp.comparison(np.asarray(Image.open(packet['tasks'][i]['image']).convert('RGB')),doc['conditions']).save(a.output/f'comparison_{i:03d}.jpg',quality=95)
    atomic_json(a.output/'summary.json',summary)
    atomic_json(a.output/'report_manifest.json',dict(contract=prov,report_code_sha256=digest(Path(__file__)),
        files={p.name:digest(p) for p in [a.output/'summary.json',*a.output.glob('external_*.json'),*a.output.glob('comparison_*.jpg')]}))
    print(summary,flush=True)


if __name__=='__main__':report(exp.defaults().parse_args())
