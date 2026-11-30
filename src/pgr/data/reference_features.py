"""Reproduce frozen GPR FE-reference features for preprocessing QA only.

LEGACY definition: CSTATUS=2 (sticking only), not total normal contact.
Preserved to reproduce the frozen GPR workbook. New physical-contact analysis
must use an explicit policy from pgr.data.abaqus_contact.
Uses source CSTATUS, never a Contact AI predictor input. Predicted contact
features need a separately validated coordinate-to-contact rule.
"""
import numpy as np
from pgr.data.abaqus_contact import cstatus_mask


def reference_features(raw, *, policy='legacy_sticking'):
    """Legacy default reproduces frozen workbook; main statistics pass normal_contact."""
    ref = raw['reference_position_m']
    final = raw['position_m'][-1]
    faces = raw['face']
    body = raw['body_id']
    triangles = ref[faces.T]
    reference_area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],
                                            triangles[:,2]-triangles[:,0]),axis=1)/2
    vertex_area = np.zeros(len(ref),dtype=float)
    for corner in range(3):
        np.add.at(vertex_area,faces[corner],reference_area/3)
    substrate_motion = (final[body==1,2]-ref[body==1,2]).mean()
    down_um = -(final[:,2]-ref[:,2]-substrate_motion)*1e6
    status = raw['cstatus'][-1]
    closed = cstatus_mask(status, policy=policy, required=body==0)
    pdms_faces = faces[:,raw['face_body_id']==0].T
    tri = final[pdms_faces]
    deformed_area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    ref_pdms = reference_area[raw['face_body_id']==0].sum()
    result = dict(contact_fraction_reference_surface=float(deformed_area[closed[pdms_faces].all(1)].sum()/ref_pdms),
                  reference_underside_area_um2=float(ref_pdms*1e12),
                  pdms_underside_node_count=int((body==0).sum()),
                  missing_cstatus_pdms=int((~np.isfinite(status[body==0])).sum()))
    for source,name in [('tip','tip'),('middle','nontip')]:
        mask = raw['region_'+source]
        result[name+'_down_mean_um'] = float(np.average(down_um[mask],weights=vertex_area[mask]))
        result[name+'_closed_node_fraction'] = float(closed[mask].mean())
        result[name+'_node_count'] = int(mask.sum())
    return result
