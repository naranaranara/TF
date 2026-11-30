"""Compare numerical source to old/new snapshots across package relocation."""
import ast
from pathlib import Path

MODEL_PATHS = {
    'pgr/inference.py': 'pgr/inference.py',
    'pgr/models/gnn.py': 'pgr/models/gnn.py',
    'pgr/models/refiner.py': 'contact_ai/models/refiner.py',
    'pgr/geometry/refiner.py': 'contact_ai/geometry.py',
}


def verify_model_source(current_src, snapshot_src):
    """Allow only the known import relocation; all other AST nodes must match."""
    checked=[]
    for current, old in MODEL_PATHS.items():
        actual=Path(current_src)/current
        frozen=Path(snapshot_src)/current
        if not frozen.exists():
            frozen=Path(snapshot_src)/old
        a=ast.parse(actual.read_text(encoding='utf-8-sig'))
        b=ast.parse(frozen.read_text(encoding='utf-8-sig'))
        for node in ast.walk(b):
            if isinstance(node,ast.ImportFrom) and node.module=='contact_ai.geometry':
                node.module='pgr.geometry.refiner'
        if ast.dump(a,include_attributes=False)!=ast.dump(b,include_attributes=False):
            raise ValueError('Model implementation differs from frozen run: '+current)
        checked.append(current)
    return checked
