"""Preserve disconnected high-response regions, not calibrated joint certainty."""
import cv2
import numpy as np

SETTINGS = dict(relative_support=.95, numerical_atol=1e-6, numerical_rtol=1e-6,
                connectivity=8, max_regions=4, broad_span_px=3.,
                automatic_deployment=False, measurement_eligible=False)
LOWER = (13,14,15,16)


def validate(heatmap):
    h = np.asarray(heatmap, dtype=np.float64)
    if h.ndim!=2 or min(h.shape)<3 or not np.isfinite(h).all():
        raise ValueError('Finite 2D heatmap, at least 3x3, required')
    return h


def regions(h, threshold, tolerance):
    # Connected superlevel regions preserve modes without averaging distinct limbs.
    count, labels = cv2.connectedComponents(np.uint8(h>=threshold), connectivity=8)
    result = []
    for label in range(1,count):
        yx = np.argwhere(labels==label)
        peak = float(h[labels==label].max())
        tied = yx[h[yx[:,0],yx[:,1]]>=peak-tolerance]
        center = tied.mean(0)
        distance = ((tied-center)**2).sum(1)
        chosen = tied[int(np.argmin(distance))]
        span = np.ptp(yx,axis=0)
        result.append(dict(xy=[int(chosen[1]),int(chosen[0])],peak=peak,
                           support_pixels=len(yx),span_xy=[int(span[1]),int(span[0])]))
    # Spatial order is independent of which nearly equal peak wins argmax.
    result.sort(key=lambda r:(r['xy'][1],r['xy'][0]))
    return result


def modes(heatmap):
    h = validate(heatmap)
    peak = float(h.max())
    base = dict(raw_peak=peak, score_is_probability=False, measurement_eligible=False,
                identity_verified=False, selected_xy=None)
    if peak<=0:
        return dict(base,status='nonpositive',regions=[],region_count=0,numeric_regions=[],
                    numeric_region_count=0,truncated=False,broad_support=False)
    tolerance = SETTINGS['numerical_atol']+SETTINGS['numerical_rtol']*abs(peak)
    numeric = regions(h,peak-tolerance,tolerance)
    support = regions(h,max(peak*SETTINGS['relative_support'],peak-tolerance if peak<tolerance else 0.),tolerance)
    broad = any(max(r['span_xy'])>SETTINGS['broad_span_px'] for r in support)
    status = ('numeric_multimodal' if len(numeric)>1 else
              'multimodal' if len(support)>1 else 'broad_support' if broad else 'single_region')
    if status=='single_region':
        base['selected_xy'] = support[0]['xy']
    return dict(base,status=status,regions=support[:SETTINGS['max_regions']],region_count=len(support),
                numeric_regions=numeric[:SETTINGS['max_regions']],numeric_region_count=len(numeric),
                truncated=len(support)>SETTINGS['max_regions'] or len(numeric)>SETTINGS['max_regions'],
                broad_support=broad)


def project(record, affine, image_wh=(640,360)):
    matrix = np.asarray(affine,float)
    size = np.asarray(image_wh,float)
    if matrix.shape!=(2,3) or not np.isfinite(matrix).all() or size.shape!=(2,) or (size<=0).any():
        raise ValueError('Finite inverse official affine and positive image size required')
    def one(r):
        xy = matrix@np.r_[r['xy'],1.]
        return dict(r,image_xy=xy.tolist(),in_image=bool(((xy>=0)&(xy<size)).all()))
    output = dict(record,regions=[one(r) for r in record['regions']],
                  numeric_regions=[one(r) for r in record['numeric_regions']],selected_image_xy=None)
    if record['selected_xy'] is not None:
        xy = matrix@np.r_[record['selected_xy'],1.]
        if ((xy>=0)&(xy<size)).all():
            output['selected_image_xy'] = xy.tolist()
        else:
            output['status'] = 'outside_image'
    return output


def decode_pair(heatmaps, affines):
    h = np.asarray(heatmaps)
    a = np.asarray(affines)
    if h.shape!=(2,17,96,72) or a.shape!=(2,2,3) or not np.isfinite(h).all():
        raise ValueError('Official paired COCO17 maps and inverse affines required')
    return [dict(slot=p,joint=j,**project(modes(h[p,j]),a[p])) for p in (0,1) for j in LOWER]
