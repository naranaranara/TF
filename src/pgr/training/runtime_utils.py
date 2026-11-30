from contextlib import contextmanager
import numpy as np
import torch, random, math, json, hashlib, csv
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def gradient_summary(module):
    squared = 0.
    present = nonzero = 0
    finite = True
    for p in module.parameters():
        if p.grad is not None:
            present += 1
            finite = finite and bool(torch.isfinite(p.grad).all())
            nonzero += int(bool(torch.count_nonzero(p.grad)))
            squared += float(p.grad.detach().double().square().sum())
    return dict(norm=math.sqrt(squared), tensors_with_grad=present,
        tensors_nonzero=nonzero, finite=finite)


class CorrectionAccumulator:
    """Exact pooled PDMS-node percentiles, over all observed predictions."""
    def __init__(self):
        self.values = []
        self.predictions = 0
        self.bc_max_error_m = 0.
        self.cross_case_edges = 0
        self.connectivity_builds = 0

    def add(self, info):
        self.predictions += 1
        for i, values in enumerate(info['correction_norms_um']):
            while len(self.values) <= i:
                self.values.append([])
            self.values[i].append(values.numpy())
        self.bc_max_error_m = max(self.bc_max_error_m, info['bc_max_error_m'])
        self.cross_case_edges += info['cross_case_edges']
        self.connectivity_builds += info['connectivity_builds']

    def summary(self):
        result = dict(scope='pooled PDMS nodes across physical predictions; micrometres',
            physical_predictions=self.predictions, bc_max_error_m=self.bc_max_error_m,
            cross_case_edges=self.cross_case_edges, connectivity_builds=self.connectivity_builds)
        for i, chunks in enumerate(self.values, 1):
            values = np.concatenate(chunks) if chunks else np.zeros(1)
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite correction diagnostic.')
            result['correction_%d_um' % i] = dict(mean=float(values.mean()),
                p95=float(np.percentile(values, 95)), maximum=float(values.max()),
                samples=int(sum(len(a) for a in chunks)))
        return result


def rng_payload(window_rng):
    numpy_state = np.random.get_state()
    return dict(window_rng_state=window_rng.getstate(), python_rng_state=random.getstate(),
        numpy_rng_state=dict(name=numpy_state[0], keys=numpy_state[1].tolist(),
            position=numpy_state[2], has_gauss=numpy_state[3], cached_gaussian=numpy_state[4]),
        torch_rng_state=torch.get_rng_state(),
        cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(checkpoint, window_rng):
    window_rng.setstate(checkpoint['window_rng_state'])
    random.setstate(checkpoint['python_rng_state'])
    n = checkpoint['numpy_rng_state']
    np.random.set_state((n['name'],np.asarray(n['keys'],dtype=np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
    if checkpoint['cuda_rng_states']:
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng_states']])



@contextmanager
def prediction_diagnostics(model, enabled):
    """Temporarily avoid CPU diagnostics when no consumer uses them."""
    previous = getattr(model, 'collect_diagnostics', True)
    model.collect_diagnostics = enabled
    try:
        yield
    finally:
        model.collect_diagnostics = previous
