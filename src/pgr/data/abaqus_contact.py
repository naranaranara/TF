"""Explicit Abaqus CSTATUS policies; never infer stick/slip from geometric gap.

Numeric mapping verified with the installed Abaqus Viewer (see docs/
experiment_records/contact_postprocessing_20261124/abaqus_contact_contract_v1/
numeric_status_legend.png). Bonded is kept separate
from closed hard contact: the PNAS pre-retract parent must not contain it.
"""
import numpy as np

STATUS_NAMES = {0: 'not_in_contact', 1: 'slipping', 2: 'sticking', 3: 'bonded'}
POLICIES = {
    'normal_contact': (1, 2),
    'legacy_sticking': (2,),
    'bonded': (3,),
    'attached_including_bonded': (1, 2, 3),
}


def cstatus_mask(status, *, policy, required=None):
    """Decode a named policy, rejecting unknown states on required nodes.

Missing values outside the requested surface are ignored. Missing values on
that surface are errors, never open contact. No pressure or gap fallback.
"""
    if policy not in POLICIES:
        raise ValueError('Unknown contact policy: ' + str(policy))
    status = np.asarray(status, dtype=float)
    required = np.ones(status.shape, dtype=bool) if required is None else np.broadcast_to(
        np.asarray(required, dtype=bool), status.shape)
    valid = np.isfinite(status) & np.isin(status, tuple(STATUS_NAMES))
    if np.any(required & ~valid):
        raise ValueError('Missing or unknown CSTATUS on the required contact surface')
    return required & np.isin(status, POLICIES[policy])
