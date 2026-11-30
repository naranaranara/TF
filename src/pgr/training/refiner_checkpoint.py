"""Atomic epoch checkpoints with exact configuration and RNG resume."""
from pathlib import Path
import torch
from pgr.training.runtime_utils import rng_payload, restore_rng
SCHEMA = "contact-ai-v1"

def save(path, context, optimizer, rng, epoch, best, best_epoch, provenance):
    model = context['model']
    payload = dict(schema=SCHEMA, config=context['config'], epoch=epoch,
        best=best, best_epoch=best_epoch, provenance=provenance,
        base_state_dict=model.base.state_dict(), refiner_state_dict=model.refiner.state_dict() if model.refiner is not None else None,
        optimizer=optimizer.state_dict(), **rng_payload(rng))
    save_checkpoint(path, payload)

def load(path, context, optimizer=None, rng=None, provenance=None):
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p['schema'] != SCHEMA or p['config'] != context['config']:
        raise ValueError('Checkpoint configuration differs')
    if provenance is not None and p['provenance'] != provenance:
        raise ValueError('Source or input contents changed since this run started')
    context['model'].base.load_state_dict(p['base_state_dict'], strict=True)
    if context['model'].refiner is not None:
        context['model'].refiner.load_state_dict(p['refiner_state_dict'], strict=True)
    elif p['refiner_state_dict'] is not None:
        raise ValueError('Base-only checkpoint contains refiner weights')
    if optimizer is not None: optimizer.load_state_dict(p['optimizer'])
    if rng is not None: restore_rng(p, rng)
    return p


def save_checkpoint(path, payload):
    """Atomically publish either supported checkpoint payload."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.pt')
    torch.save(payload, temporary); temporary.replace(path)
