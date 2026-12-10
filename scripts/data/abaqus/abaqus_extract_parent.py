"""Run using abaqus python. Read-only ODB -> portable surface arrays.

Supports the audited flat PNAS C3D8R/C3D6 + fixed R3D4 parent decks only.
No solver execution, ODB modification, contact-based node selection, or labels
from another geometry are used. Fail on an unsupported contract.
"""
from __future__ import print_function
import argparse
import hashlib
import json
import os
import re
import time
import numpy as np


def parse_deck(path):
    nodes, elements, types, sets, nsets, surfaces = {}, {}, {}, {}, {}, {}
    section, options = '', {}
    with open(path, 'r') as handle:
        text = handle.read()
    if re.search(r'^\*Include', text, re.I | re.M):
        raise ValueError('INCLUDE decks need explicit resolution; not supported here.')
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            parts = [x.strip() for x in line.split(',')]
            section = parts[0].upper()
            options = {}
            for part in parts[1:]:
                pair = part.split('=', 1)
                options[pair[0].upper()] = pair[1].upper() if len(pair) == 2 else True
            if section in ('*ELSET', '*NSET'):
                target = sets if section == '*ELSET' else nsets
                target.setdefault(options['ELSET' if section == '*ELSET' else 'NSET'], [])
            if section == '*SURFACE':
                surfaces[options['NAME']] = []
            continue
        values = [x.strip() for x in line.split(',') if x.strip()]
        if section == '*NODE':
            nodes[int(values[0])] = [float(x) for x in values[1:4]]
        elif section == '*ELEMENT':
            eid = int(values[0])
            elements[eid] = [int(x) for x in values[1:]]
            types[eid] = options['TYPE']
            if 'ELSET' in options:
                sets.setdefault(options['ELSET'], []).append(eid)
        elif section in ('*ELSET', '*NSET'):
            ids = [int(x) for x in values]
            if 'GENERATE' in options:
                ids = list(range(ids[0], ids[1] + 1, ids[2] if len(ids) > 2 else 1))
            target = sets if section == '*ELSET' else nsets
            target[options['ELSET' if section == '*ELSET' else 'NSET']].extend(ids)
        elif section == '*SURFACE' and options.get('TYPE') == 'ELEMENT':
            surfaces[options['NAME']].append((values[0].upper(), values[1].upper()))
    return text, nodes, elements, types, sets, nsets, surfaces


HEX = {'S1': (0, 1, 2, 3), 'S2': (4, 5, 6, 7), 'S3': (0, 1, 5, 4),
       'S4': (1, 2, 6, 5), 'S5': (2, 3, 7, 6), 'S6': (3, 0, 4, 7)}
WEDGE = {'S1': (0, 1, 2), 'S2': (3, 4, 5), 'S3': (0, 1, 4, 3),
         'S4': (1, 2, 5, 4), 'S5': (2, 0, 3, 5)}


def surface_faces(name, nodes, elements, types, sets, surfaces):
    result = []
    for set_name, side in surfaces[name]:
        for eid in sets[set_name]:
            typ = types[eid]
            connectivity = elements[eid]
            if typ == 'C3D8R':
                local = HEX[side]
            elif typ == 'C3D6':
                local = WEDGE[side]
            elif typ == 'R3D4' and side in ('SPOS', 'SNEG'):
                local = (0, 1, 2, 3)
            else:
                raise ValueError('Unsupported element/face: %s %s' % (typ, side))
            labels = [connectivity[i] for i in local]
            xyz = np.asarray([nodes[n] for n in labels])
            normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
            if typ == 'R3D4':
                flip = normal[2] < 0
            else:
                center = np.asarray([nodes[n] for n in connectivity]).mean(axis=0)
                flip = np.dot(normal, xyz.mean(axis=0) - center) < 0
            if flip:
                labels = labels[::-1]
            result.append((eid, side, labels))
    return result


def mesh_arrays(config, parsed):
    _, nodes, elements, types, sets, nsets, surfaces = parsed
    pdms_all = surface_faces('S_PDMS_STAMP', nodes, elements, types, sets, surfaces)
    base = config['tip_base_z_mm']
    lower = [face for face in pdms_all if max(nodes[n][2] for n in face[2]) <= base + 1e-9]
    if not lower or len(lower) == len(pdms_all):
        raise ValueError('Lower-surface selection did not remove upper/side faces.')
    silicon = surface_faces('S_SILICON_TOP', nodes, elements, types, sets, surfaces)
    label_map, labels, coords, body = {}, [], [], []
    # Keep PDMS nodes exactly. Merge coincident rigid-silicon mesh vertices only.
    for bid, faces in enumerate((lower, silicon)):
        by_coord = {}
        for node in sorted(set(n for face in faces for n in face[2])):
            key = tuple(round(float(v), 12) for v in nodes[node])
            if bid == 1 and key in by_coord:
                label_map[node] = by_coord[key]
                continue
            idx = len(labels)
            label_map[node] = idx
            by_coord[key] = idx
            labels.append(node)
            coords.append(nodes[node])
            body.append(bid)
    tris, face_bodies, face_sources = [], [], []
    for bid, faces in enumerate((lower, silicon)):
        for eid, side, ids in faces:
            indices = [label_map[n] for n in ids]
            local_tris = [(0, 1, 2)] if len(ids) == 3 else [(0, 1, 2), (0, 2, 3)]
            for triangle in local_tris:
                tris.append([indices[i] for i in triangle])
                face_bodies.append(bid)
                face_sources.append(eid)
    coords, body = np.asarray(coords, dtype=np.float64) * 1e-3, np.asarray(body, dtype=np.int64)
    tris = np.asarray(tris, dtype=np.int64)
    free = np.ones((len(labels), 3), dtype=np.bool_)
    free[body == 1] = False
    for name, axis in (('XSYM_PDMS', 0), ('YSYM_PDMS', 1)):
        for node in nsets[name]:
            if node in label_map:
                free[label_map[node], axis] = False
    tip = (body == 0) & (coords[:, 2] < base * 1e-3 - 1e-11)
    middle = (body == 0) & (np.abs(coords[:, 2] - base * 1e-3) <= 1e-11)
    if not tip.any() or not middle.any():
        raise ValueError('Empty geometric tip or flat-underside region.')
    return dict(node_labels=np.asarray(labels, dtype=np.int64), reference_position_m=coords,
                body_id=body, face=tris.T, face_body_id=np.asarray(face_bodies, dtype=np.int64),
                face_source_element=np.asarray(face_sources, dtype=np.int64),
                free_dof_mask=free, region_tip=tip, region_middle=middle), {
        'pdms_surface_nodes_before': len(set(n for f in pdms_all for n in f[2])),
        'pdms_surface_nodes_after': int((body == 0).sum()),
        'silicon_nodes_after_coordinate_merge': int((body == 1).sum()),
        'lower_surface_element_faces': len(lower),
        'selection': 'Initial S_PDMS_STAMP faces entirely at/below tip-base z; no contact labels used',
        'region_tip': 'Initial underside nodes strictly below tip-base plane (tip slopes and apex)',
        'region_middle': 'Initial flat underside nodes on tip-base plane; provisional anatomical definition',
        'excluded': 'upper and vertical backing surfaces, interior nodes, both reference points',
        'silicon_vertex_merge': 'Only exactly coincident rigid substrate vertices merged at 1e-12 mm rounding'
    }


def value_data(value):
    try:
        return value.data
    except Exception:
        return value.dataDouble


def nodal_array(field, idx, instance_name, width, index_cache):
    """Vectorized ODB block access; same label contract as FieldValue access."""
    output = np.full((len(idx), width), np.nan, dtype=np.float64)
    for block in field.bulkDataBlocks:
        if block.instance.name != instance_name:
            continue
        labels = np.asarray(block.nodeLabels, dtype=np.int64)
        key = labels.tobytes()
        if key not in index_cache:
            mapped = np.fromiter((idx.get(int(label), -1) for label in labels), dtype=np.int64)
            keep = np.flatnonzero(mapped >= 0)
            index_cache[key] = keep, mapped[keep]
        keep, destination = index_cache[key]
        if not len(keep):
            continue
        try:
            data = np.asarray(block.data)
        except Exception:
            data = np.asarray(block.dataDouble)
        data = data.reshape(len(labels), width)
        output[destination] = data[keep]
    return output


def extract(config_path):
    from odbAccess import openOdb
    with open(config_path, 'r') as handle:
        config = json.load(handle)
    base = os.path.splitext(config['odb'])[0]
    if os.path.exists(base + '.lck'):
        raise RuntimeError('Source ODB locked: refusing extraction.')
    with open(base + '.sta', 'r') as handle:
        status = handle.read().upper()
    if 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' not in status:
        raise RuntimeError('No successful STA completion marker.')
    if any(marker in status for marker in ('TERMINATED', 'FATAL ERROR', 'NOT COMPLETED')):
        raise RuntimeError('Source status contains a failure marker.')
    parsed = parse_deck(config['input'])
    expected = -config['preload_total_mN'] * 1e-3 / config['symmetry_factor']
    loads = re.findall(r'^STAMP_RP,\s*3,\s*([-+.0-9Ee]+)\s*$', parsed[0], re.M)
    if len(loads) != 3 or any(abs(float(v) - expected) > 1e-12 for v in loads):
        raise ValueError('Preload metadata does not match all three source CLOAD entries.')
    ramp = re.search(r'\*Amplitude, name=AMP_PRELOAD_S10, definition=SMOOTH STEP\s*\n([^\n]+)', parsed[0], re.I)
    if not ramp:
        raise ValueError('Unsupported preload amplitude; inspect source before adapting.')
    ramp_values = [float(x) for x in ramp.group(1).split(',') if x.strip()]
    if not np.allclose(ramp_values, [0, 0, config['preload_ramp_numerical_s'], 1], rtol=1e-9, atol=1e-12):
        raise ValueError('Unexpected preload ramp.')
    out = config['output']
    if os.path.exists(os.path.join(out, 'raw_surface.npz')):
        raise RuntimeError('Output already exists: refusing overwrite.')
    if not os.path.isdir(out):
        os.makedirs(out)
    mesh, mesh_report = mesh_arrays(config, parsed)
    idx = dict((int(n), i) for i, n in enumerate(mesh['node_labels']))
    n = len(idx)
    s = float(config['scale_factor_s'])
    arrays = dict((key, []) for key in ('position_m', 'velocity_odb_m_s', 'acceleration_odb_m_s2',
                                       'cpress_Pa', 'copen_m', 'cstatus'))
    frames = []
    odb = openOdb(path=config['odb'], readOnly=True)
    started = time.time()
    history = {}
    scalar_invalid_counts = dict(CPRESS=0, COPEN=0, CSTATUS=0)
    index_cache = {}
    try:
        # Detect a stale/replaced INP rather than silently attaching wrong coordinates.
        odb_nodes = dict((int(node.label), node.coordinates) for node in odb.rootAssembly.instances[config['instance']].nodes)
        mesh_error_mm = max(float(np.max(np.abs(np.asarray(odb_nodes[int(label)]) - mesh['reference_position_m'][i] * 1000)))
                            for i, label in enumerate(mesh['node_labels']))
        if mesh_error_mm > 1e-7:
            raise ValueError('Source INP/ODB reference mesh mismatch: %g mm' % mesh_error_mm)
        offset = 0.0
        step_names = list(odb.steps.keys())
        if len(step_names) != 3:
            raise ValueError('Expected exactly preload, hold, mass-reset-settle parent steps.')
        for phase, step_name in enumerate(step_names):
            if ('PRELOAD', 'HOLD', 'MASS_RESET_SETTLE')[phase] not in step_name.upper():
                raise ValueError('Unexpected step order: ' + step_name)
            step = odb.steps[step_name]
            history[step_name] = {}
            for region_name, region in step.historyRegions.items():
                selected = dict((key, [[float(t), float(v)] for t, v in output.data])
                                for key, output in region.historyOutputs.items()
                                if key in ('ALLIE', 'ALLKE', 'ALLSE', 'ALLVD', 'ALLWK', 'ETOTAL', 'U3', 'V3', 'RF3'))
                if selected:
                    history[step_name][region_name] = selected
            for fi, frame in enumerate(step.frames):
                vectors = {}
                for key in ('U', 'V', 'A'):
                    a = nodal_array(frame.fieldOutputs[key], idx, config['instance'], 3, index_cache)
                    if not np.isfinite(a).all():
                        raise ValueError('Missing vector output %s at %s frame %d' % (key, step_name, fi))
                    vectors[key] = a
                arrays['position_m'].append(mesh['reference_position_m'] + vectors['U'] * 1e-3)
                arrays['velocity_odb_m_s'].append(vectors['V'] * 1e-3 / s)
                arrays['acceleration_odb_m_s2'].append(vectors['A'] * 1e-3 / s ** 2)
                for prefix, target, factor in (('CPRESS', 'cpress_Pa', 1e6), ('COPEN', 'copen_m', 1e-3), ('CSTATUS', 'cstatus', 1)):
                    keys = [k for k in frame.fieldOutputs.keys() if k.upper().startswith(prefix)]
                    if len(keys) != 1:
                        raise ValueError('Expected unique %s field, found %s' % (prefix, keys))
                    scalar = nodal_array(frame.fieldOutputs[keys[0]], idx, config['instance'], 1, index_cache).ravel()
                    invalid = np.isfinite(scalar) & (np.abs(scalar) > 1e20)
                    scalar_invalid_counts[prefix] += int(invalid.sum())
                    scalar[invalid] = np.nan
                    scalar *= factor
                    arrays[target].append(scalar)
                frames.append({'raw_frame': len(frames), 'step_id': phase, 'step_name': step_name,
                               'frame_in_step': fi, 'time_numerical_s': offset + float(frame.frameValue),
                               'time_physical_s': s * (offset + float(frame.frameValue)),
                               'step_time_numerical_s': float(frame.frameValue)})
                if fi % 40 == 0 or fi == len(step.frames) - 1:
                    print('Extracted %s frame %d/%d; elapsed %.1f s' % (step_name, fi, len(step.frames)-1, time.time()-started), flush=True)
            offset += float(step.frames[-1].frameValue)
    finally:
        odb.close()
    mesh.update(dict((key, np.asarray(value)) for key, value in arrays.items()))
    np.savez_compressed(os.path.join(out, 'raw_surface.npz'), **mesh)
    with open(config['input'], 'rb') as handle:
        input_byte_hash = hashlib.sha256(handle.read()).hexdigest()
    manifest = {'schema': 'pnas-surface-raw-v1', 'config': config, 'frames': frames,
                'mesh': mesh_report, 'input_sha256': input_byte_hash,
                'input_text_normalized_sha256': hashlib.sha256(parsed[0].encode('utf-8')).hexdigest(),
                'source_odb_bytes': os.path.getsize(config['odb']),
                'source_odb_mtime': os.path.getmtime(config['odb']),
                'units': {'length': 'm', 'time': 'physical-equivalent s', 'force': 'N'},
                'time_conversion': 't_phys=s*t_num; V_phys=1e-3*V_odb/s; A_phys=1e-3*A_odb/s^2',
                'quality': 'DATA_EXTRACTION_ONLY; solver completion is not physics/training acceptance',
                'unknown_contact_outputs': 'NaN for absent records and Abaqus sentinel values with magnitude >1e20; never converted to zero',
                'invalid_scalar_records_to_nan': scalar_invalid_counts,
                'source_reference_mesh_max_error_mm': mesh_error_mm}
    with open(os.path.join(out, 'raw_manifest.json'), 'w') as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    with open(os.path.join(out, 'parent_history.json'), 'w') as handle:
        json.dump(dict(units='N, mm, numerical s; energies N mm; QC only, never graph inputs', steps=history), handle)
    print(json.dumps({'output': out, 'frames': len(frames), 'mesh': mesh_report}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    extract(parser.parse_args().config)
