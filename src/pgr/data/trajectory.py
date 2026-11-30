"""PNAS parent splits, transition continuity and staged graph sequences."""
from pathlib import Path
import hashlib, json, math
import torch


def read_adapter(root):
    """Retain the historical call signature; all current runs use one adapter.

    root selects dataset files, not a second executable implementation.
    The bundled dataset adapter remains untouched as distribution provenance.
    """
    from pgr.data import pnas
    return pnas


def read_split(root, split_path):
    split = json.loads(split_path.read_text(encoding='utf-8'))
    ids = [case for part in ('train', 'valid', 'test') for case in split[part]]
    if any(not split[p] for p in ('train', 'valid', 'test')) or len(ids) != len(set(ids)):
        raise ValueError('Each partition needs distinct parents; parent leakage is forbidden.')
    for case in ids:
        if Path(case).name != case or case in ('.', '..'):
            raise ValueError(f'Invalid parent ID: {case}')
    digest = hashlib.sha256((root / 'dataset_manifest.json').read_bytes())
    digest.update(json.dumps({p: split[p] for p in ('train', 'valid', 'test')}, sort_keys=True).encode())
    return split, digest.hexdigest()


def load_sequences(adapter, root, split, partitions):
    result = {}
    for part in partitions:
        result[part] = []
        for case in split[part]:
            graphs, payload = adapter.load_case(root / 'cases' / case / 'graphs_coarse.pt')
            if not graphs:
                raise ValueError(f'Empty trajectory: {case}')
            for i, g in enumerate(graphs):
                dt = float(g.graph_level[1])
                if not math.isfinite(dt) or dt <= 0:
                    raise ValueError(f'Nonpositive/nonfinite dt: {case}, transition {i}')
                if i + 1 < len(graphs):
                    nxt = graphs[i + 1]
                    if not torch.equal(g.r_nxtstp, nxt.x[:, :3]):
                        raise ValueError(f'Discontinuous trajectory: {case}, transition {i}')
                    actual_dt = float(nxt.graph_level[2] - g.graph_level[2])
                    if not math.isclose(actual_dt, dt, rel_tol=1e-4, abs_tol=1e-9):
                        raise ValueError(f'Time/dt mismatch: {case}, transition {i}')
            result[part].append((case, graphs, float(payload['collision_radius_m'])))
    return result


def graph_list(sequences):
    return [g for _, graphs, _ in sequences for g in graphs]
