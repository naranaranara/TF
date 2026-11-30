"""Resolve archived PNAS metadata into this self-contained workspace.

Checkpoint tensors and original provenance are retained byte-for-byte; old
absolute path strings are translated in memory before accessing any files.
"""
from pathlib import Path
import json
from pgr._paths import ROOT as HERE
OLD_PROJECT = 'C:/Users/Owner/Desktop/racadsi_clean-sasa/prg'
OLD_SWEEP = 'E:/PNAS_sensitivity'


def canonical_checkpoint(value):
    """Resolve only registered byte-identical checkpoint aliases."""
    path = Path(value)
    try:
        relative = path.relative_to(HERE).as_posix()
    except ValueError:
        return value
    registry = HERE/'configs/checkpoint_aliases.json'
    if registry.exists():
        destination = json.loads(registry.read_text(encoding='utf-8')).get(relative)
        if destination:
            return str(HERE/destination)
    return value


def localize_paths(value):
    if isinstance(value, dict):
        return {k:localize_paths(v) for k,v in value.items()}
    if isinstance(value, list):
        return [localize_paths(v) for v in value]
    if isinstance(value, tuple):
        return tuple(localize_paths(v) for v in value)
    if isinstance(value, Path):
        return Path(localize_paths(str(value)))
    if isinstance(value, str):
        normalized = value.replace('\\','/')
        # The workspace was moved from E:/PNAS; retain archived metadata on disk.
        old_workspace = 'E:/PNAS'
        if normalized.lower() == old_workspace.lower():
            normalized = str(HERE).replace('\\', '/')
            value = str(HERE)
        elif normalized.lower().startswith(old_workspace.lower() + '/'):
            value = str(HERE.joinpath(*normalized[len(old_workspace) + 1:].split('/')))
            normalized = value.replace('\\', '/')
        for old, new in [
            (str(HERE/'results/PNAS/seed11_20260914_135452').replace('\\','/'), HERE/'checkpoints/seed11_source'),
            (OLD_PROJECT+'/results/PNAS/seed11_20260914_135452', HERE/'checkpoints/seed11_source'),
            (str(HERE/'results/PNAS/PF_R7_R15_seed11_20260919').replace('\\','/'), HERE/'experiments/PF_R7_R15_seed11_20260919'),
            (str(HERE/'results/PNAS/R15_G4_followup_seed11_20260919').replace('\\','/'), HERE/'experiments/R15_G4_followup_seed11_20260919'),
            (str(HERE/'results/PNAS/seed11_continue100_20260914_155850').replace('\\','/'), HERE/'experiments/seed11_continue100_20260914_155850'),
            (OLD_SWEEP,HERE/'results/sensitivity'), (OLD_PROJECT,HERE)
        ]:
            if normalized.lower()==old.lower():
                return canonical_checkpoint(str(new))
            if normalized.lower().startswith(old.lower()+'/'):
                return canonical_checkpoint(str(new.joinpath(*normalized[len(old)+1:].split('/'))))
        return canonical_checkpoint(value)
    return value
