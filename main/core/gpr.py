"""Default tip_collapse GPR. Forces are in mN, lengths in µm."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky
from sklearn.isotonic import IsotonicRegression

from pgr import AREA

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "data_files/gpr/v2/pnas_gpr_data.csv"
CONFIG = json.loads((ROOT / "main/core/config/folds_rf3_v2.json").read_text(encoding="utf-8"))
TIP_MODEL = "tip_collapse"
FLOOR = 1e-12
TARGET = "target_pull_off_four_tip_mN"
GROUP = "split_group"
TEST_PARENTS = set(CONFIG["fixed_test"])
COLLAPSE = "tip_relief_reduction_over_mesh_height"
BOTTOM = "nontip_closed_node_fraction"
DOWN = "nontip_down_mean_um"
SURFACES = ROOT / "data_files/PNAS_dataset_v2"
LOW_FORCE_MN = 0.030


# %% 1. Training labels and FE geometry

def data_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def load_tables(path):
    path = Path(path)
    samples = pd.read_csv(path, encoding="utf-8-sig")
    columns = ["parent_id", AREA, BOTTOM]
    parents = pd.read_csv(path.with_name("pnas_parent_features.csv"), usecols=columns, encoding="utf-8-sig")
    return samples.merge(
        parents[columns], left_on=GROUP, right_on="parent_id", how="left", validate="many_to_one"
    )


def training_rows(data, path, verbose):
    test = data[GROUP].isin(TEST_PARENTS)
    train = data.loc[~test & data[TARGET].notna()].copy()
    if train[[AREA, DOWN, BOTTOM]].isna().any().any():
        raise ValueError("Missing parent geometry for a training sample.")
    if train.empty or not np.isfinite(train[TARGET]).all() or (train[TARGET] <= 0).any():
        raise ValueError("Training requires positive, finite four-tip force labels.")
    if verbose:
        print(f"[data] {Path(path).name} sha1 {data_hash(path)}")
        print(
            f"       Training: {train[GROUP].nunique()} parents, {len(train)} rows. Held out: {test.sum()} rows."
        )
    return train


def load_train(path, verbose=True):
    return training_rows(load_tables(path), path, verbose)


def with_fe_state(frame, dataset=SURFACES):
    """Compute tip compression from the final activation geometry for these parents only."""
    from pgr import fe_contact, tip_collapse_fraction

    result = frame.copy()
    values = {}
    for pid, part in frame.groupby(GROUP):
        geo, closed, pos = fe_contact(dataset, pid)
        middle = geo["region_middle"].astype(bool)
        if not np.allclose(closed[middle].mean(), part[BOTTOM], atol=1e-8, rtol=0):
            raise ValueError(f"{pid}: FE bottom contact differs between mesh and force table.")
        values[pid] = tip_collapse_fraction(geo, pos)
    result[COLLAPSE] = result[GROUP].map(values)
    return result


# %% 2. Preload / height split fitted on training parents

def low_force(frame):
    return frame.groupby(GROUP)[TARGET].transform("mean").to_numpy() < LOW_FORCE_MN


def load_height(frame):
    """Engineering ratio in mN/um, using the total preload and nominal tip height."""
    load = frame["preload_total_mN"].to_numpy(float)
    height = frame["tip_height_um"].to_numpy(float)
    if not (np.isfinite(load).all() and np.isfinite(height).all() and (load > 0).all() and (height > 0).all()):
        raise ValueError("Positive finite total preload and height are required.")
    return load / height


def ratio_boundary(frame):
    low = low_force(frame)
    if not low.any() or low.all():
        raise ValueError("Both force regimes must occur in training.")
    ratio = load_height(frame)
    lo, hi = float(ratio[low].max()), float(ratio[~low].min())
    if lo >= hi:
        raise ValueError("Overlapping P/H regimes: no separating threshold on this training set.")
    return dict(threshold=(lo + hi) / 2, units="mN/um", largest_low_ratio=lo, smallest_high_ratio=hi)


# %% 3. One GP per force regime

class TipGP:
    """Linear trend kernel plus a Matérn-3/2 component. Fit log µN for low force and mN for high force."""

    def __init__(self, frame, low):
        self.low = low
        self.amplitude = 0.1 if low else 0.05
        self._fit(frame)

    def _fit(self, frame):
        self.x = self.basis(frame)
        force = frame[TARGET].to_numpy(float)
        y = np.log(force * 1000) if self.low else force
        noise = 0.08 if self.low else 0.02
        K = self.kernel(self.x, self.x) + np.eye(len(y)) * noise ** 2
        self.alpha = cho_solve((cholesky(K, lower=True), True), y)

    def basis(self, frame):
        speed = frame["physical_retract_speed_um_s"].to_numpy(float)
        if not (np.isfinite(speed).all() and (speed > 0).all()):
            raise ValueError("Positive finite retraction speed required.")
        h = frame["tip_height_um"].to_numpy(float) / 10
        v = np.log(speed / 500)
        compression = 0.5 * frame[COLLAPSE]
        if self.low:
            columns = [np.log(h), 0.2 * v, compression]
        else:
            columns = [frame[AREA], (frame[DOWN] / 10) ** 2, 0.1 * v, compression]
        x = np.column_stack(columns).astype(float)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite contact-state features.")
        return x

    def kernel(self, x, z):
        k = 1.0 + x @ z.T
        if self.amplitude:
            r = np.sqrt(3) * np.linalg.norm(x[:, None, :] - z[None, :, :], axis=2) / 0.3
            k += self.amplitude ** 2 * (1.0 + r) * np.exp(-r)
        return k

    def predict(self, frame):
        mean = self.kernel(self.basis(frame), self.x) @ self.alpha
        return np.maximum(FLOOR, np.exp(mean) / 1000 if self.low else mean)


# %% 4. Fit and predict tip_collapse

class TipCollapse:
    """Calibrate area from P/H, retaining the supplied tip compression and bottom motion."""

    def __init__(self, frame):
        self.info = ratio_boundary(frame)
        self.threshold = self.info["threshold"]
        parents = frame.drop_duplicates(GROUP)
        self.area_curve = IsotonicRegression(out_of_bounds="clip").fit(
            np.log(load_height(parents)), parents[AREA]
        )
        low = low_force(frame)
        self.tip = TipGP(frame.loc[low], True)
        self.col = TipGP(frame.loc[~low], False)

    def inputs(self, frame):
        ratio = load_height(frame)
        values = frame.copy()
        values[AREA] = self.area_curve.predict(np.log(ratio))
        return values, ratio < self.threshold

    def predict(self, frame):
        values, low = self.inputs(frame)
        force = np.empty(len(frame))
        for gp, sel in ((self.tip, low), (self.col, ~low)):
            if sel.any():
                force[sel] = gp.predict(values.loc[sel])
        return force, low

    def diagnostics(self, frame):
        """Flag conditions requiring review without clipping the geometry or altering force estimates."""
        log_q = np.log(load_height(frame))
        ratio_out = (log_q < self.area_curve.X_min_) | (log_q > self.area_curve.X_max_)
        compression = frame[COLLAPSE].to_numpy(float)
        if not np.isfinite(compression).all():
            raise ValueError("Nonfinite tip compression.")
        return dict(outside_training_ratio=bool(ratio_out.any()),
                    reversed_tip_relief=bool((compression > 1).any()),
                    increased_tip_relief=bool((compression < 0).any()))


def fit_split(frame, *, dataset=SURFACES):
    """Fit on one training fold, reading FE surface data only for its parents."""
    if COLLAPSE not in frame:
        frame = with_fe_state(frame, dataset)
    model = TipCollapse(frame)
    return model, model.info
