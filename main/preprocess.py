"""Prepare v2 data. Run extract and extend in Abaqus Python, other tasks in the PyTorch environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "main/core"))


# %% 1. Abaqus surface extraction and settle restart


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


HEX = {
    'S1': (0, 1, 2, 3),
    'S2': (4, 5, 6, 7),
    'S3': (0, 1, 5, 4),
    'S4': (1, 2, 6, 5),
    'S5': (2, 3, 7, 6),
    'S6': (3, 0, 4, 7),
}
WEDGE = {'S1': (0, 1, 2), 'S2': (3, 4, 5), 'S3': (0, 1, 4, 3), 'S4': (1, 2, 5, 4), 'S5': (2, 0, 3, 5)}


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
    return (
        dict(
            node_labels=np.asarray(labels, dtype=np.int64),
            reference_position_m=coords,
            body_id=body,
            face=tris.T,
            face_body_id=np.asarray(face_bodies, dtype=np.int64),
            face_source_element=np.asarray(face_sources, dtype=np.int64),
            free_dof_mask=free,
            region_tip=tip,
            region_middle=middle,
        ),
        {
            'pdms_surface_nodes_before': len(set(n for f in pdms_all for n in f[2])),
            'pdms_surface_nodes_after': int((body == 0).sum()),
            'silicon_nodes_after_coordinate_merge': int((body == 1).sum()),
            'lower_surface_element_faces': len(lower),
            'selection': 'Initial S_PDMS_STAMP faces entirely at/below tip-base z; no contact labels used',
            'region_tip': 'Initial underside nodes strictly below tip-base plane (tip slopes and apex)',
            'region_middle': 'Initial flat underside nodes on tip-base plane; provisional anatomical definition',
            'excluded': 'upper and vertical backing surfaces, interior nodes, both reference points',
            'silicon_vertex_merge': 'Only exactly coincident rigid substrate vertices merged at 1e-12 mm rounding',
        },
    )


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
    ramp = re.search(
        r'\*Amplitude, name=AMP_PRELOAD_S10, definition=SMOOTH STEP\s*\n([^\n]+)', parsed[0], re.I
    )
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
    arrays = dict(
        (key, [])
        for key in (
            'position_m',
            'velocity_odb_m_s',
            'acceleration_odb_m_s2',
            'cpress_Pa',
            'copen_m',
            'cstatus',
        )
    )
    frames = []
    odb = openOdb(path=config['odb'], readOnly=True)
    started = time.time()
    history = {}
    scalar_invalid_counts = dict(CPRESS=0, COPEN=0, CSTATUS=0)
    index_cache = {}
    try:
        # Detect a stale/replaced INP rather than silently attaching wrong coordinates.
        odb_nodes = dict(
            (int(node.label), node.coordinates)
            for node in odb.rootAssembly.instances[config['instance']].nodes
        )
        mesh_error_mm = max(
            float(np.max(np.abs(np.asarray(odb_nodes[int(label)]) - mesh['reference_position_m'][i] * 1000)))
            for i, label in enumerate(mesh['node_labels'])
        )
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
                selected = dict(
                    (key, [[float(t), float(v)] for t, v in output.data])
                    for key, output in region.historyOutputs.items()
                    if key in ('ALLIE', 'ALLKE', 'ALLSE', 'ALLVD', 'ALLWK', 'ETOTAL', 'U3', 'V3', 'RF3')
                )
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
                for prefix, target, factor in (
                    ('CPRESS', 'cpress_Pa', 1e6),
                    ('COPEN', 'copen_m', 1e-3),
                    ('CSTATUS', 'cstatus', 1),
                ):
                    keys = [k for k in frame.fieldOutputs.keys() if k.upper().startswith(prefix)]
                    if len(keys) != 1:
                        raise ValueError('Expected unique %s field, found %s' % (prefix, keys))
                    scalar = nodal_array(
                        frame.fieldOutputs[keys[0]], idx, config['instance'], 1, index_cache
                    ).ravel()
                    invalid = np.isfinite(scalar) & (np.abs(scalar) > 1e20)
                    scalar_invalid_counts[prefix] += int(invalid.sum())
                    scalar[invalid] = np.nan
                    scalar *= factor
                    arrays[target].append(scalar)
                frames.append(
                    {
                        'raw_frame': len(frames),
                        'step_id': phase,
                        'step_name': step_name,
                        'frame_in_step': fi,
                        'time_numerical_s': offset + float(frame.frameValue),
                        'time_physical_s': s * (offset + float(frame.frameValue)),
                        'step_time_numerical_s': float(frame.frameValue),
                    }
                )
                if fi % 40 == 0 or fi == len(step.frames) - 1:
                    print(
                        'Extracted %s frame %d/%d; elapsed %.1f s'
                        % (step_name, fi, len(step.frames) - 1, time.time() - started),
                        flush=True,
                    )
            offset += float(step.frames[-1].frameValue)
    finally:
        odb.close()
    mesh.update(dict((key, np.asarray(value)) for key, value in arrays.items()))
    np.savez_compressed(os.path.join(out, 'raw_surface.npz'), **mesh)
    with open(config['input'], 'rb') as handle:
        input_byte_hash = hashlib.sha256(handle.read()).hexdigest()
    manifest = {
        'schema': 'pnas-surface-raw-v1',
        'config': config,
        'frames': frames,
        'mesh': mesh_report,
        'input_sha256': input_byte_hash,
        'input_text_normalized_sha256': hashlib.sha256(parsed[0].encode('utf-8')).hexdigest(),
        'source_odb_bytes': os.path.getsize(config['odb']),
        'source_odb_mtime': os.path.getmtime(config['odb']),
        'units': {'length': 'm', 'time': 'physical-equivalent s', 'force': 'N'},
        'time_conversion': 't_phys=s*t_num; V_phys=1e-3*V_odb/s; A_phys=1e-3*A_odb/s^2',
        'quality': 'DATA_EXTRACTION_ONLY; solver completion is not physics/training acceptance',
        'unknown_contact_outputs': 'NaN for absent records and Abaqus sentinel values with magnitude >1e20; never converted to zero',
        'invalid_scalar_records_to_nan': scalar_invalid_counts,
        'source_reference_mesh_max_error_mm': mesh_error_mm,
    }
    with open(os.path.join(out, 'raw_manifest.json'), 'w') as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    with open(os.path.join(out, 'parent_history.json'), 'w') as handle:
        json.dump(
            dict(units='N, mm, numerical s; energies N mm; QC only, never graph inputs', steps=history),
            handle,
        )
    print(json.dumps({'output': out, 'frames': len(frames), 'mesh': mesh_report}, indent=2))


def extend(config_path):
    """Append a completed settle restart without modifying the ODB."""
    from odbAccess import openOdb

    with open(config_path) as stream:
        config = json.load(stream)
    out = config['output']
    with open(os.path.join(out, 'raw_manifest.json')) as stream:
        manifest = json.load(stream)
    if manifest.get('extension_appended'):
        raise RuntimeError('Settle extension already appended.')
    source = config['extension_odb']
    base = os.path.splitext(source)[0]
    if os.path.exists(base + '.lck'):
        raise RuntimeError('Extension ODB is locked.')
    with open(base + '.sta') as stream:
        status = stream.read().upper()
    if 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' not in status or any(
        x in status for x in ('TERMINATED', 'FATAL ERROR', 'NOT COMPLETED')
    ):
        raise RuntimeError('Extension lacks successful solver completion evidence.')
    with open(config['extension_input']) as stream:
        deck = stream.read()
    if not re.search(r'^\*Restart,\s*read,\s*step=3\s*$', deck, re.M | re.I):
        raise ValueError('Expected a restart from base parent step 3.')
    loads = re.findall(r'^STAMP_RP,\s*3,\s*([-+.0-9Ee]+)\s*$', deck, re.M)
    expected = -config['preload_total_mN'] * 1e-3 / config['symmetry_factor']
    if len(loads) != 1 or abs(float(loads[0]) - expected) > 1e-12:
        raise ValueError('Extension load differs from parent.')
    with np.load(os.path.join(out, 'raw_surface.npz'), allow_pickle=False) as raw:
        data = {key: raw[key].copy() for key in raw.files}
    idx = {int(label): i for i, label in enumerate(data['node_labels'])}
    reference = data['reference_position_m']
    scale = float(config['scale_factor_s'])
    arrays = {
        key: []
        for key in (
            'position_m',
            'velocity_odb_m_s',
            'acceleration_odb_m_s2',
            'cpress_Pa',
            'copen_m',
            'cstatus',
        )
    }
    original_frames = len(manifest['frames'])
    offset = manifest['frames'][-1]['time_numerical_s']
    cache = {}
    odb = openOdb(path=source, readOnly=True)
    try:
        names = list(odb.steps.keys())
        if len(names) != 1 or 'SETTLE_EXTEND' not in names[0].upper():
            raise ValueError('Expected exactly one settle-extension step.')
        step = odb.steps[names[0]]
        initial = (
            reference
            + nodal_array(step.frames[0].fieldOutputs['U'], idx, config['instance'], 3, cache) * 1e-3
        )
        jump = float(np.max(np.abs(initial - data['position_m'][-1])))
        if jump > 1e-9:
            raise ValueError('Base/restart position discontinuity exceeds 1 nm: %g m' % jump)
        for fi in range(1, len(step.frames)):
            frame = step.frames[fi]
            vectors = {
                key: nodal_array(frame.fieldOutputs[key], idx, config['instance'], 3, cache)
                for key in ('U', 'V', 'A')
            }
            if not all(np.isfinite(a).all() for a in vectors.values()):
                raise ValueError('Missing extension vector field.')
            arrays['position_m'].append(reference + vectors['U'] * 1e-3)
            arrays['velocity_odb_m_s'].append(vectors['V'] * 1e-3 / scale)
            arrays['acceleration_odb_m_s2'].append(vectors['A'] * 1e-3 / scale ** 2)
            for prefix, target, factor in [
                ('CPRESS', 'cpress_Pa', 1e6),
                ('COPEN', 'copen_m', 1e-3),
                ('CSTATUS', 'cstatus', 1),
            ]:
                keys = [k for k in frame.fieldOutputs.keys() if k.upper().startswith(prefix)]
                if len(keys) != 1:
                    raise ValueError('Expected unique extension contact field: ' + prefix)
                values = nodal_array(frame.fieldOutputs[keys[0]], idx, config['instance'], 1, cache).ravel()
                values[np.isfinite(values) & (np.abs(values) > 1e20)] = np.nan
                arrays[target].append(values * factor)
            manifest['frames'].append(
                dict(
                    raw_frame=len(manifest['frames']),
                    step_id=2,
                    step_name=names[0],
                    frame_in_step=fi,
                    time_numerical_s=offset + float(frame.frameValue),
                    time_physical_s=scale * (offset + float(frame.frameValue)),
                    step_time_numerical_s=float(frame.frameValue),
                    source_segment='settle_extension',
                )
            )
            if fi % 40 == 0:
                print('Appended settle frame %d/%d' % (fi, len(step.frames) - 1), flush=True)
    finally:
        odb.close()
    for key, values in arrays.items():
        data[key] = np.concatenate([data[key], np.asarray(values)], axis=0)
    manifest.update(
        extension_appended=True,
        extension_odb=source,
        extension_input=config['extension_input'],
        extension_input_sha256=hashlib.sha256(deck.encode()).hexdigest(),
        extension_source_bytes=os.path.getsize(source),
        extension_boundary_jump_m=jump,
        extension_original_frames=original_frames,
        extension_note='Duplicate restart initial frame removed; same held load and settle phase; no activation/retract.',
    )
    # Retain the original extraction for provenance.
    os.rename(os.path.join(out, 'raw_surface.npz'), os.path.join(out, 'raw_surface_base.npz'))
    os.rename(os.path.join(out, 'raw_manifest.json'), os.path.join(out, 'raw_manifest_base.json'))
    np.savez_compressed(os.path.join(out, 'raw_surface.npz'), **data)
    with open(os.path.join(out, 'raw_manifest.json'), 'w') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
    print('Extended parent written: %d frames' % len(manifest['frames']), flush=True)


# %% 2. Graph generation and dataset validation


def graphs(args):
    import torch
    from pgr import build

    torch.set_num_threads(2)
    for parent in args.parents:
        if Path(parent).name != parent or parent in (".", ".."):
            raise ValueError("Each parent must be a case ID.")
        build(args.dataset / "cases" / parent, mode="coarse", with_cache=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check(dataset, parent):
    import torch
    from pgr import load_sequences

    case = dataset / 'cases' / parent
    for name in ('raw_manifest.json', 'raw_surface.npz', 'graphs_coarse.pt'):
        if not (case / name).is_file():
            raise FileNotFoundError(f'{parent}: missing {name}')
    sequence = load_sequences(dataset, dict(test=[parent]), ['test'])['test'][0]  # Continuity and dt checks.
    graphs = sequence[1]
    with np.load(case / 'raw_surface.npz', allow_pickle=False) as raw:
        position = raw['position_m']
        if not np.isfinite(position).all():
            raise ValueError(f'{parent}: nonfinite FE positions')
        if not np.array_equal(raw['region_tip'] | raw['region_middle'], raw['body_id'] == 0):
            raise ValueError(f'{parent}: tip/middle regions must cover the PDMS underside')
        for graph in graphs:
            if not torch.isfinite(graph.x).all() or not torch.isfinite(graph.r_nxtstp).all():
                raise ValueError(f'{parent}: nonfinite graph')
            if not torch.equal(graph.r_nxtstp, torch.from_numpy(position[int(graph.raw_target)]).float()):
                raise ValueError(f'{parent}: graph target differs from the FE positions')
            keys = graph.keys() if callable(graph.keys) else graph.keys
            if any(key.lower().startswith(('cpress', 'cstatus', 'copen')) for key in keys):
                raise ValueError(f'{parent}: contact labels must not enter the graph')
    phases = [int(graph.phase_id) for graph in graphs]
    if phases[0] != 0 or phases != sorted(phases) or set(phases) != {0, 1, 2}:
        raise ValueError(f'{parent}: the trajectory must run preload -> hold -> settle')
    return dict(
        parent=parent,
        transitions=len(graphs),
        graph_sha256=sha256(case / 'graphs_coarse.pt'),
        raw_sha256=sha256(case / 'raw_surface.npz'),
    )


def manifest(args, parser):
    import torch
    from pgr import GRAPH_COLUMNS

    dataset = args.dataset.resolve()
    target = dataset / 'dataset_manifest.json'
    if target.exists() and not args.replace:
        parser.error(f'{target} exists. Use --replace only if no running training depends on it.')
    torch.set_num_threads(2)
    parents = sorted(p.name for p in (dataset / 'cases').iterdir() if p.is_dir())
    cases = []
    for parent in parents:
        cases.append(check(dataset, parent))
        print(f'checked {parent}: {cases[-1]["transitions"]} transitions', flush=True)
    target.write_text(
        json.dumps(
            dict(
                schema='pnas-dataset-manifest-v2',
                graph_columns=GRAPH_COLUMNS,
                units='m, N, physical-equivalent s',
                cases=cases,
            ),
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    print(f'wrote {target} ({len(cases)} cases)', flush=True)


def tables(args):
    """Join approved four-tip force labels to final FE geometry by parent."""
    import pandas as pd
    from pgr import fe_contact, gpr_features, parent_design

    target = "target_pull_off_four_tip_mN"
    speed = "physical_retract_speed_um_s"
    cols = ["sample_id", "split_group", "tip_height_um", "preload_total_mN", speed, target]
    labels = pd.read_csv(args.labels, usecols=cols, encoding="utf-8-sig")[cols]
    if (labels.empty or labels[cols[:-1]].isna().any().any() or labels[target].isna().all()
            or labels.sample_id.duplicated().any()
            or labels.duplicated(["split_group", speed]).any()):
        raise ValueError("Require design metadata, at least one force label and unique samples and parent-speed pairs.")
    values = np.concatenate([labels[cols[2:-1]].to_numpy(float).ravel(), labels[target].dropna().to_numpy(float)])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Design values, speeds and forces must be positive and finite.")
    approved = None
    if args.parent_features:
        approved = pd.read_csv(args.parent_features, encoding="utf-8-sig").set_index("parent_id", verify_integrity=True)
    records = []
    for pid, rows in labels.groupby("split_group", sort=False):
        if not re.fullmatch(r"H\d+p\d+_P\d+p\d+_s\d+", pid):
            raise ValueError(f"Invalid parent ID {pid!r}.")
        if not np.allclose(rows[cols[2:4]], parent_design(pid), rtol=0, atol=1e-8):
            raise ValueError(f"Design metadata does not match {pid}.")
        if approved is not None and pid in approved.index:
            keys = ["contact_fraction_reference_surface", "tip_closed_node_fraction",
                    "nontip_closed_node_fraction", "tip_down_mean_um", "nontip_down_mean_um"]
            features = approved.loc[pid, keys].astype(float).to_dict()
            if not np.isfinite(list(features.values())).all():
                raise ValueError(f"Missing approved geometry for {pid}.")
        else:
            geometry, closed, position = fe_contact(args.dataset, pid)
            features = gpr_features(geometry, position, closed)
        records.append(dict(parent_id=pid, **features))
    parents = pd.DataFrame(records)
    for key in ("tip_down_mean_um", "nontip_down_mean_um"):
        labels[key] = labels.split_group.map(parents.set_index("parent_id")[key])
    args.output.mkdir(parents=True, exist_ok=True)
    samples_path = args.output / "pnas_gpr_data.csv"
    parents_path = args.output / "pnas_parent_features.csv"
    if samples_path.exists() or parents_path.exists():
        raise FileExistsError("Choose an output directory without existing force tables.")
    parents.to_csv(parents_path, index=False, encoding="utf-8-sig")
    labels.to_csv(samples_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(parents)} parents and {labels[target].count()} force labels to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for name, help_text in (
        ("extract", "Extract parent surfaces from an ODB"),
        ("extend", "Append a completed settle restart"),
    ):
        tasks.add_parser(name, help=help_text).add_argument("--config", required=True)
    graph = tasks.add_parser("graphs", help="Create coarse graphs and contact pair caches")
    graph.add_argument("--dataset", type=Path, required=True)
    graph.add_argument("--parents", nargs="+", required=True)
    check_data = tasks.add_parser("manifest", help="Verify trajectories and write dataset_manifest.json")
    check_data.add_argument("--dataset", type=Path, required=True)
    check_data.add_argument("--replace", action="store_true", help="Replace an existing dataset manifest")
    table = tasks.add_parser("tables", help="Build the GPR tables from approved labels and FE surfaces")
    table.add_argument("--dataset", type=Path, required=True)
    table.add_argument("--labels", type=Path, required=True)
    table.add_argument("--parent-features", type=Path, help="Preserve approved features for existing parents.")
    table.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "extract":
        extract(args.config)
    elif args.task == "extend":
        extend(args.config)
    elif args.task == "graphs":
        graphs(args)
    elif args.task == "manifest":
        manifest(args, parser)
    else:
        tables(args)


if __name__ == "__main__":
    main()
