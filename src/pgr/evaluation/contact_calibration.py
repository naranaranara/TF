"""Train-only regional gap calibration and predictor-only GPR feature export."""
import numpy as np

REGIONS = ('tip', 'middle')


def reference_geometry(source):
    """Copy only initial geometry/topology; no FE outcome/contact labels."""
    keys = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')
    result = {key: np.array(source[key], copy=True) for key in keys}
    reference = result['reference_position_m']; si = result['body_id'] == 1
    surface = reference[si]
    if not len(surface) or np.ptp(surface[:,2]) > 1e-12:
        raise ValueError('Require stationary planar silicon geometry.')
    result['plane_z'] = float(surface[:,2].mean())
    result['low_xy'] = surface[:,:2].min(0); result['high_xy'] = surface[:,:2].max(0)
    triangles = reference[result['face'].T]
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=1)/2
    si_area = area[result['face_body_id'] == 1].sum()
    if not np.isclose(si_area, np.prod(result['high_xy']-result['low_xy']), rtol=1e-6, atol=1e-24):
        raise ValueError('Si mesh must cover its full rectangular footprint.')
    result['reference_face_area_m2'] = area
    weights = np.zeros(len(reference))
    for corner in range(3): np.add.at(weights, result['face'][corner], area/3)
    result['reference_vertex_area_m2'] = weights
    pdms = result['body_id'] == 0
    tip, middle = (result['region_'+r].astype(bool) for r in REGIONS)
    if np.any(tip & middle) or not np.array_equal(tip | middle, pdms):
        raise ValueError('Tip and middle must partition the PDMS underside.')
    return result


def gaps_and_footprint(geometry, position):
    position = np.asarray(position)
    if position.shape != geometry['reference_position_m'].shape or not np.isfinite(position).all():
        raise ValueError('Require finite positions matching the reference node order.')
    si = geometry['body_id'] == 1
    if not np.allclose(position[si], geometry['reference_position_m'][si], rtol=0, atol=1e-10):
        raise ValueError('Si moved: fixed-plane contact rule is not applicable.')
    inside = ((position[:,:2] >= geometry['low_xy']-1e-12)
              & (position[:,:2] <= geometry['high_xy']+1e-12)).all(1)
    inside &= geometry['body_id'] == 0
    return (position[:,2]-geometry['plane_z'])*1e6, inside


def contact_mask(geometry, position, thresholds_um):
    gap, inside = gaps_and_footprint(geometry, position)
    closed = np.zeros(len(gap), dtype=bool)
    for region in REGIONS:
        threshold = float(thresholds_um[region])
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError('Contact tolerance must be finite and nonnegative.')
        mask = geometry['region_'+region].astype(bool)
        closed |= mask & inside & (gap <= threshold)
    return closed


def gpr_features(geometry, position, closed):
    """Same node-fraction/deformed-area/displacement definitions as frozen GPR."""
    reference = geometry['reference_position_m']; faces = geometry['face'].T
    weights = geometry['reference_vertex_area_m2']
    pdms_faces = faces[geometry['face_body_id'] == 0]
    triangles = position[pdms_faces]
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=1)/2
    denominator = geometry['reference_face_area_m2'][geometry['face_body_id'] == 0].sum()
    result = dict(contact_fraction_reference_surface=float(area[np.asarray(closed)[pdms_faces].all(1)].sum()/denominator))
    si = geometry['body_id'] == 1
    motion = (position[si,2]-reference[si,2]).mean()
    down = -(position[:,2]-reference[:,2]-motion)*1e6
    for region, name in (('tip','tip'),('middle','nontip')):
        mask = geometry['region_'+region].astype(bool)
        result[name+'_closed_node_fraction'] = float(np.asarray(closed)[mask].mean())
        result[name+'_down_mean_um'] = float(np.average(down[mask], weights=weights[mask]))
    return result


def calibrated_features(geometry, position, calibration):
    """Inference API: only predicted coordinates, reference geometry and fitted thresholds."""
    return gpr_features(geometry, position, contact_mask(geometry, position, calibration['thresholds_um']))


def fit_thresholds(samples, train_ids, grid):
    """Equal parent weight; minimize regional contact-fraction MAE on TRAIN only.

    Break ties by larger macro node F1, then smaller tolerance. Empty/empty F1
    is 1 for tie-breaking only. No GPR force labels or validation inputs.
    """
    ids = [sample['parent'] for sample in samples]
    if len(ids) != len(set(ids)) or set(ids) != set(train_ids) or not ids:
        raise ValueError('Calibration samples must exactly match distinct train parents.')
    grid = np.asarray(grid, dtype=float)
    if not np.isfinite(grid).all() or (grid < 0).any() or len(grid) == 0:
        raise ValueError('Invalid threshold grid.')
    prepared = []
    for sample in samples:
        geometry = sample['geometry']; position = sample['position']
        gap, inside = gaps_and_footprint(geometry, position)
        prepared.append((sample, gap, inside))
    selected = {}; scores = {}
    for region in REGIONS:
        rows = []
        for threshold in grid:
            errors = []; f1s = []
            for sample, gap, inside in prepared:
                mask = sample['geometry']['region_'+region].astype(bool)
                prediction = (inside & (gap <= threshold))[mask]
                truth = sample['closed'][mask]
                errors.append(float(abs(prediction.mean()-truth.mean())))
                tp = int((prediction & truth).sum()); denom = int(prediction.sum()+truth.sum())
                f1s.append(2*tp/denom if denom else 1.)
            rows.append(dict(threshold_um=float(threshold), mean_absolute_fraction_error=float(np.mean(errors)),
                             macro_f1_tiebreak=float(np.mean(f1s))))
        best = min(rows, key=lambda x:(round(x['mean_absolute_fraction_error'],12),
                    -round(x['macro_f1_tiebreak'],12), x['threshold_um']))
        selected[region] = best['threshold_um']
        scores[region] = dict(selected=best, at_search_boundary=best['threshold_um'] in (float(grid.min()),float(grid.max())), candidates=rows)
    return dict(schema='pnas-regional-contact-calibration-v1', fit_partition='train',
        fit_parents=list(train_ids), thresholds_um=selected,
        objective='Equal-parent regional closed-node-fraction MAE; ties: higher macro node F1 then lower tolerance.',
        empty_f1_policy='Empty/empty is 1 only in the fit tie-break; reported undefined F1 stays null.',
        selection=scores)
