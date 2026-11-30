"""PNAS contact F1 diagnostics on exported one-step and closed-loop predictions.

Primary labels: unmodified Abaqus CSTATUS in {1,2} (slipping or sticking).
CPRESS-positive contact is secondary QC only.
Predicted labels: current PDMS vertex lies in the finite silicon XY footprint
and signed vertical gap <= tolerance. Negative gaps count as contact, so F1
does not penalize penetration depth. The fixed silicon mesh is verified planar
and rectangular. Frozen training pairs are never reused.

No threshold is selected by optimizing test F1. Report a fixed tolerance sweep,
plus geometric-reference agreement and phase-specific metrics.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np
import torch
from pgr.data.abaqus_contact import cstatus_mask

DEFAULT_DATA = Path(__file__).resolve().parents[3] / 'data_files/PNAS_GPR_aligned_v1'
THRESHOLDS_UM = (0., .01, .05, .1, .2, .5)
PRESSURE_THRESHOLD_PA = 1e-9


def confusion(truth, prediction, mask):
    tp = int(np.count_nonzero(mask & truth & prediction))
    fp = int(np.count_nonzero(mask & ~truth & prediction))
    fn = int(np.count_nonzero(mask & truth & ~prediction))
    tn = int(np.count_nonzero(mask & ~truth & ~prediction))
    divide = lambda a, b: float(a / b) if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, evaluated=tp+fp+fn+tn,
                gt_positive=tp+fn, predicted_positive=tp+fp,
                precision=divide(tp, tp+fp), recall=divide(tp, tp+fn),
                f1=divide(2*tp, 2*tp+fp+fn), iou=divide(tp, tp+fp+fn))


def contact_masks(position, body, low, high, plane_z, tolerance_um):
    pdms = body == 0
    points = position[:, pdms]
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite prediction; cannot silently omit failed states.')
    # 1e-12 m only handles equality/float rounding at the footprint boundary.
    inside = ((points[:, :, :2] >= low - 1e-12) &
              (points[:, :, :2] <= high + 1e-12)).all(axis=-1)
    return inside & ((points[:, :, 2] - plane_z) <= tolerance_um * 1e-6)


def evaluate(args):
    case_root = args.data_root / 'cases' / args.case_id
    payload = torch.load(case_root / 'graphs_coarse.pt', map_location='cpu', weights_only=True)
    raw = np.load(case_root / 'raw_surface.npz')
    records = payload['records']
    indices = np.array([int(g['raw_target']) for g in records])
    phases = np.array([int(g['phase_id']) for g in records])
    body = raw['body_id']
    pdms = body == 0
    pressure = raw['cpress_Pa'][indices][:, pdms]
    pressure_finite = np.isfinite(pressure)
    pressure_contact = pressure > PRESSURE_THRESHOLD_PA
    status = raw['cstatus'][indices][:, pdms]
    status_contact = cstatus_mask(status, policy='normal_contact')
    status_valid = np.ones_like(status_contact, dtype=bool)
    gt = np.stack([g['r_nxtstp'].numpy() for g in records])
    np.testing.assert_allclose(gt, raw['position_m'][indices], rtol=1e-6, atol=1e-11)
    si = raw['reference_position_m'][body == 1]
    if np.ptp(si[:, 2]) > 1e-12:
        raise ValueError('This evaluator requires a planar silicon surface.')
    low, high = si[:, :2].min(0), si[:, :2].max(0)
    plane_z = float(si[:, 2].mean())
    faces = raw['face'][:, raw['face_body_id'] == 1].T
    triangles = raw['reference_position_m'][faces]
    mesh_area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]),axis=1).sum()/2
    rectangle_area = float(np.prod(high-low))
    if not math.isclose(mesh_area, rectangle_area, rel_tol=1e-6):
        raise ValueError('Silicon triangles do not have the area of the full rectangle.')
    # Also verify the actual regular grid connectivity expected in this dataset.
    if len(si) != len(np.unique(si[:,0])) * len(np.unique(si[:,1])):
        raise ValueError('Expected a complete rectangular silicon grid.')
    predictions = {}
    for stage in ('base', 'prg', 'pushforward'):
        data = np.load(args.run_root / 'prediction_preview' / f'{args.case_id}_{stage}.npz')
        np.testing.assert_array_equal(data['body_id'], body)
        np.testing.assert_allclose(data['reference_position_m'][1:], gt, atol=1e-11, rtol=1e-6)
        predictions[(stage, 'one_step')] = data['one_step_position_m']
        predictions[(stage, 'rollout')] = data['rollout_position_m'][1:]
        for value in predictions[(stage, 'one_step')], predictions[(stage, 'rollout')]:
            np.testing.assert_allclose(value[:, body==1], np.broadcast_to(si, value[:, body==1].shape), rtol=0, atol=1e-11)

    summary_rows, frame_rows = [], []
    reference_checks = []
    for tolerance in THRESHOLDS_UM:
        geometry_gt = contact_masks(gt, body, low, high, plane_z, tolerance)
        reference_checks.append(dict(tolerance_um=tolerance,
                                     micro=confusion(status_contact, geometry_gt, status_valid),
                                     final=confusion(status_contact[-1], geometry_gt[-1], status_valid[-1])))
        for (stage, mode), position in predictions.items():
            pred = contact_masks(position, body, low, high, plane_z, tolerance)
            for label, truth, valid in [('abaqus_cstatus', status_contact, status_valid),
                                        ('abaqus_cpress_qc', pressure_contact, pressure_finite),
                                        ('reference_geometry', geometry_gt, np.ones_like(geometry_gt, dtype=bool))]:
                frames = []
                for i in range(len(records)):
                    row = dict(case_id=args.case_id, label=label, tolerance_um=tolerance,
                               stage=stage, mode=mode, step=i+1, raw_target=int(indices[i]),
                               phase=int(phases[i]), **confusion(truth[i], pred[i], valid[i]))
                    frames.append(row)
                    frame_rows.append(row)
                all_scores = confusion(truth, pred, valid)
                nonempty = [row['f1'] for row in frames if row['f1'] is not None]
                active = [row['f1'] for row in frames if row['gt_positive'] > 0]
                row = dict(case_id=args.case_id, label=label, tolerance_um=tolerance,
                           stage=stage, mode=mode, **all_scores,
                           frame_macro_f1=float(np.mean(nonempty)) if nonempty else None,
                           active_frame_macro_f1=float(np.mean(active)) if active else None,
                           both_empty_frames=sum(row['gt_positive']==0 and row['predicted_positive']==0 for row in frames),
                           final_f1=frames[-1]['f1'], final_precision=frames[-1]['precision'],
                           final_recall=frames[-1]['recall'], final_tp=frames[-1]['tp'],
                           final_fp=frames[-1]['fp'], final_fn=frames[-1]['fn'],
                           final_gt_positive=frames[-1]['gt_positive'], final_predicted_positive=frames[-1]['predicted_positive'],
                           phases={str(phase): confusion(truth[phases==phase], pred[phases==phase], valid[phases==phase])
                                   for phase in np.unique(phases)})
                summary_rows.append(row)

    output = args.output_dir or args.run_root / 'contact_f1_diagnostic'
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        'case_id':args.case_id, 'evaluation_partition':'test', 'frames':len(records),
        'pdms_nodes':int(pdms.sum()), 'primary_label':'Abaqus CSTATUS in {1,2} at raw_target frames', 'reference_contact_policy':'normal_contact',
        'pressure_threshold_Pa':PRESSURE_THRESHOLD_PA,
        'pressure_finite_count':int(pressure_finite.sum()), 'pressure_total_count':int(pressure_finite.size),
        'pressure_vs_status_disagree_nodes':int(np.count_nonzero(pressure_finite & np.isfinite(status) & ((status>0) != pressure_contact))),
        'thresholds_um':list(THRESHOLDS_UM), 'display_tolerance_um':.1,
        'tolerance_policy':'Fixed diagnostic sweep, not optimized or calibrated on test; 0.1 um is a display value, not an established acceptance threshold.',
        'prediction_rule':'PDMS vertex inside finite silicon footprint and fresh signed z gap <= tolerance; no frozen cache or future target used to form prediction mask',
        'aggregation':'micro F1 from TP/FP/FN summed over 68 predicted transitions; final-frame and phase-specific scores also provided',
        'empty_policy':'F1 null when both truth and prediction have no positives; no automatic perfect-score empty frames; undefined precision/recall are null',
        'unknown_label_policy':'unknown/missing required CSTATUS fails; nonfinite pressure excluded from secondary QC only',
        'silicon_xy_m':[low.tolist(),high.tolist()], 'silicon_plane_z_m':plane_z,
        'silicon_triangle_area_m2':float(mesh_area), 'silicon_rectangle_area_m2':rectangle_area,
        'limitations':['One held-out parent; node-label overlap, not exact continuous contact area.',
                       'F1 counts penetration as contact and does not measure penetration depth.',
                       'CPRESS is an Abaqus QC output, not a training target; source reports contact-output discontinuities at phase boundaries.',
                       'Geometry-reference F1 and CPRESS-reference F1 are different metrics.'],
        'reference_geometry_vs_cstatus':reference_checks, 'results':summary_rows}
    (output/'contact_f1_report.json').write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
    for name, rows in [('summary.csv',summary_rows),('stepwise.csv',frame_rows)]:
        flat=[{k:v for k,v in r.items() if k!='phases'} for r in rows]
        with (output/name).open('w',newline='',encoding='utf-8-sig') as file:
            writer=csv.DictWriter(file,fieldnames=list(flat[0]))
            writer.writeheader();writer.writerows(flat)
    primary=[r for r in summary_rows if r['tolerance_um']==.1 and r['label']=='abaqus_cstatus']
    print(json.dumps({'output':str(output.resolve()),'primary_at_0p1um':primary,
                      'cstatus_geometry_baselines':reference_checks},indent=2))




def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=DEFAULT_DATA)
    p.add_argument('--case-id',default='H11p6_P1p0_s10')
    p.add_argument('--output-dir',type=Path)
    evaluate(p.parse_args())

if __name__ == '__main__':
    main()
