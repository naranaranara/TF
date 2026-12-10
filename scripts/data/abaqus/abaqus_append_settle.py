"""Read a completed settle restart ODB; append it to an extracted parent NPZ.

Run with abaqus python. No solve, ODB modification or retract data is used.
"""
import argparse
import hashlib
import json
import os
import re
import numpy as np
from odbAccess import openOdb
from abaqus_extract_parent import nodal_array


def append(config_path):
    with open(config_path) as stream:
        config = json.load(stream)
    out = config['output']
    with open(os.path.join(out, 'raw_manifest.json')) as stream:
        manifest = json.load(stream)
    if manifest.get('extension_appended'):
        raise RuntimeError('Settle extension already appended.')
    source = config['extension_odb']
    base = os.path.splitext(source)[0]
    if os.path.exists(base+'.lck'):
        raise RuntimeError('Extension ODB is locked.')
    with open(base+'.sta') as stream:
        status = stream.read().upper()
    if 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' not in status or any(
            x in status for x in ('TERMINATED', 'FATAL ERROR', 'NOT COMPLETED')):
        raise RuntimeError('Extension lacks successful solver completion evidence.')
    with open(config['extension_input']) as stream:
        deck = stream.read()
    if not re.search(r'^\*Restart,\s*read,\s*step=3\s*$', deck, re.M|re.I):
        raise ValueError('Expected a restart from base parent step 3.')
    loads = re.findall(r'^STAMP_RP,\s*3,\s*([-+.0-9Ee]+)\s*$', deck, re.M)
    expected = -config['preload_total_mN']*1e-3/config['symmetry_factor']
    if len(loads) != 1 or abs(float(loads[0])-expected) > 1e-12:
        raise ValueError('Extension load differs from parent.')
    with np.load(os.path.join(out, 'raw_surface.npz'), allow_pickle=False) as raw:
        data = {key: raw[key].copy() for key in raw.files}
    idx = {int(label): i for i, label in enumerate(data['node_labels'])}
    reference = data['reference_position_m']
    scale = float(config['scale_factor_s'])
    arrays = {key: [] for key in ('position_m','velocity_odb_m_s','acceleration_odb_m_s2',
                                 'cpress_Pa','copen_m','cstatus')}
    original_frames = len(manifest['frames'])
    offset = manifest['frames'][-1]['time_numerical_s']
    cache = {}
    odb = openOdb(path=source, readOnly=True)
    try:
        names = list(odb.steps.keys())
        if len(names) != 1 or 'SETTLE_EXTEND' not in names[0].upper():
            raise ValueError('Expected exactly one settle-extension step.')
        step = odb.steps[names[0]]
        initial = reference + nodal_array(step.frames[0].fieldOutputs['U'], idx, config['instance'], 3, cache)*1e-3
        jump = float(np.max(np.abs(initial-data['position_m'][-1])))
        if jump > 1e-9:
            raise ValueError('Base/restart position discontinuity exceeds 1 nm: %g m' % jump)
        for fi in range(1,len(step.frames)):
            frame = step.frames[fi]
            vectors = {key: nodal_array(frame.fieldOutputs[key],idx,config['instance'],3,cache)
                       for key in ('U','V','A')}
            if not all(np.isfinite(a).all() for a in vectors.values()):
                raise ValueError('Missing extension vector field.')
            arrays['position_m'].append(reference+vectors['U']*1e-3)
            arrays['velocity_odb_m_s'].append(vectors['V']*1e-3/scale)
            arrays['acceleration_odb_m_s2'].append(vectors['A']*1e-3/scale**2)
            for prefix, target, factor in [('CPRESS','cpress_Pa',1e6),('COPEN','copen_m',1e-3),('CSTATUS','cstatus',1)]:
                keys = [k for k in frame.fieldOutputs.keys() if k.upper().startswith(prefix)]
                if len(keys) != 1:
                    raise ValueError('Expected unique extension contact field: '+prefix)
                values = nodal_array(frame.fieldOutputs[keys[0]],idx,config['instance'],1,cache).ravel()
                values[np.isfinite(values)&(np.abs(values)>1e20)] = np.nan
                arrays[target].append(values*factor)
            manifest['frames'].append(dict(raw_frame=len(manifest['frames']),step_id=2,step_name=names[0],
                frame_in_step=fi,time_numerical_s=offset+float(frame.frameValue),
                time_physical_s=scale*(offset+float(frame.frameValue)),
                step_time_numerical_s=float(frame.frameValue),source_segment='settle_extension'))
            if fi % 40 == 0:
                print('Appended settle frame %d/%d' % (fi,len(step.frames)-1),flush=True)
    finally:
        odb.close()
    for key, values in arrays.items():
        data[key] = np.concatenate([data[key],np.asarray(values)],axis=0)
    manifest.update(extension_appended=True, extension_odb=source,
                    extension_input=config['extension_input'],
                    extension_input_sha256=hashlib.sha256(deck.encode()).hexdigest(),
                    extension_source_bytes=os.path.getsize(source),
                    extension_boundary_jump_m=jump,
                    extension_original_frames=original_frames,
                    extension_note='Duplicate restart initial frame removed; same held load and settle phase; no activation/retract.')
    # Retain the just-generated base segment as provenance; existing NAS data is untouched.
    os.rename(os.path.join(out,'raw_surface.npz'),os.path.join(out,'raw_surface_base.npz'))
    os.rename(os.path.join(out,'raw_manifest.json'),os.path.join(out,'raw_manifest_base.json'))
    np.savez_compressed(os.path.join(out,'raw_surface.npz'),**data)
    with open(os.path.join(out,'raw_manifest.json'),'w') as stream:
        json.dump(manifest,stream,indent=2,sort_keys=True)
    print('Extended parent written: %d frames' % len(manifest['frames']),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    append(parser.parse_args().config)
