"""Numerical mean functions and residual GP from v4.1."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import least_squares, minimize

CONFIG = json.loads(Path(__file__).with_name("gpr_config.json").read_text(encoding="utf-8"))
W_STAMP = CONFIG["dimensions_um"]["stamp_width"]
H_POST = CONFIG["dimensions_um"]["post_height"]
FIT = CONFIG["fit"]
SIGMA_N = FIT["noise_sd"]
LS_LO, LS_HI = FIT["length_scale_span_bounds"]
N_RESTART, N_RESTART_CV = FIT["restarts"], FIT["cv_restarts"]
FLOOR, JITTER = FIT["force_floor_mN"], FIT["jitter"]
A_TIP = CONFIG["tip_area_cutoff"]
GUARD = CONFIG["gap_guard"]
A_GAP = (GUARD["area_lower"], GUARD["area_upper"], GUARD["neighbor_radius"])
GEOM, RATE, I_A, I_V = [0, 1, 2], 3, 1, 3


def features(d_mid, A, h, v):
    return np.column_stack([np.asarray(d_mid, float) / H_POST, np.asarray(A, float),
                            np.asarray(h, float) / W_STAMP,
                            np.log10(np.asarray(v, float))])


def build(df):
    X = features(df["nontip_down_mean_um"], df["contact_fraction_reference_surface"],
                 df["tip_height_um"], df["physical_retract_speed_um_s"])
    y = df["target_pull_off_four_tip_mN"].to_numpy(float)
    return X, y, df["split_group"].to_numpy(), SIGMA_N * df["sn_mult"].to_numpy(float)


def fit_mean(A, v, F, safety=0.85):
    w = A ** 2
    v0 = float((w * v).sum() / w.sum())
    u = v - v0
    c = float((A * F).sum() / (A ** 2).sum())
    den = float((w * u ** 2).sum())
    beta = float((A * u * F).sum() / den / c) if den > 1e-14 else 0.0
    bmax = safety / max(float(np.abs(u).max()), 1e-9)
    if abs(beta) > bmax:
        beta = float(np.clip(beta, -bmax, bmax))
        phi = 1 + beta * u
        c = float((A * phi * F).sum() / ((A * phi) ** 2).sum())
    return dict(c=c, beta=beta, v0=v0)


def mean_fn(p, A, v):
    return p["c"] * np.asarray(A) * (1 + p["beta"] * (np.asarray(v) - p["v0"]))


def _m52(R):
    s = np.sqrt(5.0) * R
    return (1 + s + s * s / 3) * np.exp(-s)


def _dist(A, B, ell):
    A, B = A / ell, B / ell
    return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0))


def kernel(X1, X2, ell, sf):
    geometry = _m52(_dist(X1[:, GEOM], X2[:, GEOM], ell[GEOM]))
    speed = _m52(_dist(X1[:, [RATE]], X2[:, [RATE]], ell[[RATE]]))
    return sf ** 2 * geometry * speed


class Mean:
    """kind 'col' : v3 c A g(v) (F 최소제곱)   /  'tip' : (c_t a_tip + c_m a_mid) g(v) (log 최소제곱)"""
    def __init__(self, kind, A, at, am, v, F):
        self.kind = kind
        w = A ** 2
        self.v0 = float((w * v).sum() / w.sum())
        p3 = fit_mean(A, v, F)
        if kind == "col":
            self.p = p3
            return
        bmax = 0.85 / max(float(np.abs(v - self.v0).max()), 1e-9)
        def unpack(t):
            return dict(beta=bmax * np.tanh(t[0] / bmax), ct=np.exp(t[1]), cm=np.exp(t[2]))

        def residual(t):
            return np.log(self._m(unpack(t), at, am, v)) - np.log(F)

        best = None
        for s in range(12):
            t0 = np.array([0.0, np.log(p3["c"]), np.log(p3["c"])])
            if s:
                t0 = t0 + np.random.default_rng(s).normal(0, 1, 3)
            res = least_squares(residual, t0)
            if best is None or res.cost < best.cost:
                best = res
        self.p = unpack(best.x)

    def _m(self, q, at, am, v):
        return np.maximum((q["ct"] * at + q["cm"] * am) * (1 + q["beta"] * (v - self.v0)), FLOOR)

    def __call__(self, A, at, am, v):
        if self.kind == "col":
            return np.maximum(mean_fn(self.p, A, v), FLOOR)
        return self._m(self.p, at, am, v)


class GP:
    """v3 PhysicsGP 와 같은 GP, 평균만 교체.  X: GP 입력 4개,  M: [A, a_tip, a_mid, log v]"""
    def __init__(self, kind, X, M, F, sn, restarts=N_RESTART):
        self.X = X
        self.mean = Mean(kind, *M.T, F)
        log_residual = np.log(F) - np.log(self.mean(*M.T))
        self.gm = float(log_residual.mean())
        self.gs = max(float(log_residual.std()), 1e-9)
        standardized = (log_residual - self.gm) / self.gs
        span = X.max(0) - X.min(0)
        span[span < 1e-12] = 1.0
        d = X.shape[1]
        pm = np.concatenate([np.log(max(0.7, LS_LO) * span), [0.0]])
        ps = np.concatenate([np.full(d, 0.9), [1.0]])
        bnd = [(np.log(LS_LO * s), np.log(LS_HI * s)) for s in span] + [(np.log(1e-2), np.log(1e2))]

        def nlp(th):
            e = np.exp(th)
            K = kernel(X, X, e[:d], e[d]) + np.diag(sn ** 2 + JITTER)
            try:
                L = cholesky(K, lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            return (0.5 * standardized @ cho_solve((L, True), standardized)
                    + np.log(np.diag(L)).sum() + 0.5 * (((th - pm) / ps) ** 2).sum())

        rng = np.random.default_rng(FIT["seed"])
        best = None
        for _ in range(restarts):
            start = np.array([rng.uniform(lo, hi) for lo, hi in bnd])
            result = minimize(nlp, start, method="L-BFGS-B", bounds=bnd)
            if best is None or result.fun < best.fun:
                best = result
        e = np.exp(best.x)
        self.ell, self.sf = e[:d], e[d]
        self.L = cholesky(kernel(X, X, self.ell, self.sf) + np.diag(sn ** 2 + JITTER), lower=True)
        self.alpha = cho_solve((self.L, True), standardized)

    def predict(self, Xs, Ms):
        Ks = kernel(self.X, Xs, self.ell, self.sf)
        lm = np.log(self.mean(*Ms.T)) + Ks.T @ self.alpha * self.gs + self.gm
        w = solve_triangular(self.L, Ks, lower=True)
        return np.exp(lm), np.sqrt(np.maximum(self.sf ** 2 - (w ** 2).sum(0), 1e-14)) * self.gs


class SwitchGP:
    def __init__(self, X, M, F, sn, restarts=N_RESTART):
        self.col = GP("col", X, M, F, sn, restarts)
        self.tip = GP("tip", X, M, F, sn, restarts)
        self.A_par = np.unique(M[:, 0])
        self.sd_all = float(np.log(F).std())

    def predict(self, Xs, Ms):
        """반환: F 중앙값, log sd (GapGuard 적용), 사용한 GP ('tip'/'col'), gap flag"""
        Xs, Ms = np.atleast_2d(Xs), np.atleast_2d(Ms)
        A = Ms[:, 0]
        is_tip = A < A_TIP
        m, s = np.empty(len(A)), np.empty(len(A))
        for gp, sel in ((self.tip, is_tip), (self.col, ~is_tip)):     # 고른 GPR 만 계산 (v4.1: 속도 2배)
            if sel.any():
                m[sel], s[sel] = gp.predict(Xs[sel], Ms[sel])
        lo, hi, r = A_GAP
        gap = (A > lo) & (A < hi) & ~(np.abs(A[:, None] - self.A_par[None]) < r).any(1)
        return m, np.where(gap, np.maximum(s, self.sd_all), s), np.where(is_tip, "tip", "col"), gap


def M_of(df, X):
    return np.column_stack([X[:, I_A], df["tip_closed_node_fraction"].to_numpy(float),
                            df["nontip_closed_node_fraction"].to_numpy(float), X[:, I_V]])


def build_inputs(df):
    X = features(df["nontip_down_mean_um"], df["contact_fraction_reference_surface"],
                    df["tip_height_um"], df["physical_retract_speed_um_s"])
    return X, M_of(df, X)
