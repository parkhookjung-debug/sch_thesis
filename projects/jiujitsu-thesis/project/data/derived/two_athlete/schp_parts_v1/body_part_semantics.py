"""Independent surface evidence for current pose chains, never identity/visibility GT."""
import numpy as np

PARTS = ('Background', 'Head', 'Torso', 'Upper Arms', 'Lower Arms', 'Upper Legs', 'Lower Legs')
FAMILIES = {'arm': (3, 4), 'leg': (5, 6)}


def family_maps(probabilities):
    p = np.asarray(probabilities)
    if p.ndim != 3 or p.shape[2] != len(PARTS) or not np.isfinite(p).all():
        raise ValueError('Expected finite HWC Pascal-Part probabilities')
    if np.min(p) < 0 or np.max(p) > 1 or not np.allclose(p.sum(axis=2), 1, atol=1e-4):
        raise ValueError('Invalid probability map')
    return {name: p[:, :, indices].sum(axis=2) for name, indices in FAMILIES.items()}


def sample_mass(field, points):
    field = np.asarray(field)
    xy = np.asarray(points, dtype=float)
    if field.ndim != 2 or xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError('Invalid surface sampling input')
    h, w = field.shape
    if (xy[:, 0] < 0).any() or (xy[:, 0] > w-1).any() or (xy[:, 1] < 0).any() or (xy[:, 1] > h-1).any():
        return None
    lo = np.floor(xy).astype(int)
    hi = np.minimum(lo+1, (w-1, h-1))
    dx, dy = (xy-lo).T
    a = field[lo[:, 1], lo[:, 0]]; b = field[lo[:, 1], hi[:, 0]]
    c = field[hi[:, 1], lo[:, 0]]; d = field[hi[:, 1], hi[:, 0]]
    values = (1-dy)*((1-dx)*a+dx*b)+dy*((1-dx)*c+dx*d)
    if not np.isfinite(values).all():
        return None
    return float(np.mean(values))


def surface_evidence(maps, knee, ankle):
    """Fixed five interior samples; thresholds are exploratory, not calibrated."""
    if set(maps) != set(FAMILIES) or maps['arm'].shape != maps['leg'].shape:
        raise ValueError('Invalid family maps')
    knee, ankle = np.asarray(knee, dtype=float), np.asarray(ankle, dtype=float)
    if knee.shape != (2,) or ankle.shape != (2,) or not np.isfinite([knee, ankle]).all():
        raise ValueError('Invalid chain endpoints')
    sample_points = knee[None, :]+np.linspace(.15, .85, 5)[:, None]*(ankle-knee)[None, :]
    values = {name: sample_mass(field, sample_points) for name, field in maps.items()}
    status = 'indeterminate_surface'
    if np.linalg.norm(ankle-knee) < 4 or any(v is None for v in values.values()):
        status = 'surface_unavailable'
    elif values['arm'] >= .6 and values['leg'] < .25:
        status = 'incompatible_arm_surface'
    elif values['leg'] >= .5:
        status = 'leg_surface_supported_unverified'
    return dict(status=status, mean_mass=values, sample_points=sample_points.tolist(),
                identity_verified=False, visibility_verified=False, measurement_eligible=False,
                note='Visible surface may be an occluder; leg support does not establish ownership.')
