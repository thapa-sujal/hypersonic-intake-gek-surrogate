"""Shared code for the notebooks: data loading, surrogate models, metrics and the one-mode ROM.

Everything the notebooks need is in this one file, so the repository has no package to install.
"""
import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
S = 0.21111                        # ramp surface length used to normalise the deflection, m
THICKNESS = 0.003                  # ramp thickness, m
GAMMA, CP = 1.3972, 1012.0         # steady CFD gas (molar mass 28.9 kg/kmol)
M_INF, T_INF, P_INF = 5.85, 75.0, 755.0
E_AL, RHO_AL, NU_AL = 69e9, 2713.0, 0.33   # Al 6061 at 300 K; Poisson's ratio assumed

# The TPR in data/doe_tpr.csv is integrated over owner-cell values (Sec. III.E of the paper).
# The FSI TPR history was integrated in ParaView, which gives 3.88e-4 more on the same fields,
# so it is shifted onto the same basis when it is loaded.
PARAVIEW_TO_SCRIPT = 0.381072 - 0.38146


def freestream_velocity():
    R = CP * (GAMMA - 1) / GAMMA
    return M_INF * np.sqrt(GAMMA * R * T_INF)


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
@dataclass
class DoE:
    """Ten steady baselines and their +/-0.1 mm warm starts."""
    x_m: np.ndarray       # leading-edge deflection, m
    tpr: np.ndarray
    x_up: np.ndarray      # +0.1 mm warm start
    tpr_up: np.ndarray
    x_lo: np.ndarray      # -0.1 mm warm start
    tpr_lo: np.ndarray

    @property
    def X(self):
        """Normalised input, deflection / S."""
        return self.x_m / S

    @property
    def G(self):
        """Central-difference gradient dTPR/d(dY/S), from the two warm starts."""
        return (self.tpr_up - self.tpr_lo) / ((self.x_up - self.x_lo) / S)

    @property
    def G_forward(self):
        """One-sided gradient from the +0.1 mm warm start only."""
        return (self.tpr_up - self.tpr) / ((self.x_up - self.x_m) / S)

    @property
    def grad_per_mm(self):
        return (self.tpr_up - self.tpr_lo) / ((self.x_up - self.x_lo) * 1e3)

    @property
    def x_mm(self):
        return self.x_m * 1e3

    @property
    def n(self):
        return self.x_m.size


def load_doe():
    d = pd.read_csv(DATA / "doe_tpr.csv", float_precision="round_trip")
    return DoE(d.defl_m.values, d.tpr.values, d.defl_plus_m.values, d.tpr_plus.values,
               d.defl_minus_m.values, d.tpr_minus.values)


@dataclass
class FSI:
    t_ms: np.ndarray
    defl_mm: np.ndarray   # leading-edge deflection, downward positive, zero at rest
    tpr: np.ndarray       # on the same post-processing basis as the DoE
    i_peak: int           # index of the peak deflection
    i_end: int            # index of the deflection minimum that ends the first cycle


def load_fsi():
    """FSI leading-edge history and TPR on a common 0.01 ms grid, cut where the TPR record ends."""
    le = pd.read_csv(DATA / "fsi" / "leading_edge.csv", float_precision="round_trip")
    tp = pd.read_csv(DATA / "fsi" / "tpr_response.csv", float_precision="round_trip")
    d = -le.y.values            # the exported leading-edge y is in mm
    d = d - d[0]
    keep = le.Time.values <= tp.Time.max() + 1e-9
    t, d = le.Time.values[keep], d[keep]
    tpr = np.interp(t, np.r_[0.0, tp.Time.values], np.r_[tp.TPR.values[0], tp.TPR.values])
    tpr = tpr + PARAVIEW_TO_SCRIPT
    i_pk = int(np.argmax(d))
    i_end = i_pk + int(np.argmin(d[i_pk:]))
    return FSI(t, d, tpr, i_pk, i_end)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    e = y_pred - y_true
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt(np.mean(e**2))),
                MaxAE=float(np.abs(e).max()),
                R2=float(1 - (e**2).sum() / ((y_true - y_true.mean())**2).sum()))


# ---------------------------------------------------------------------------------------------
# Surrogates. Each fit_* returns (predict, std) as functions of the normalised input.
# ---------------------------------------------------------------------------------------------
def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _smt_krg(x, y, **kw):
    from smt.surrogate_models import KRG
    m = KRG(hyper_opt="Cobyla", print_global=False, **kw)
    with _quiet():
        m.set_training_values(x.reshape(-1, 1), y)
        m.train()
    f = lambda z: m.predict_values(np.atleast_1d(z).reshape(-1, 1)).ravel()
    s = lambda z: np.sqrt(np.maximum(m.predict_variances(np.atleast_1d(z).reshape(-1, 1)).ravel(), 0))
    return f, s


def fit_ok(x, y):
    """Ordinary Kriging (constant trend), SMT KRG."""
    return _smt_krg(x, y, eval_noise=False)


def fit_uk(x, y):
    """Universal Kriging (linear trend), SMT KRG."""
    return _smt_krg(x, y, eval_noise=False, poly="linear")


def fit_gekpls(x, y, g):
    """Gradient-enhanced Kriging, SMT GEKPLS (theta0 = 0.01, extra_points = 1).

    GEKPLS is written for two or more inputs, so a constant second input with zero
    derivative is added; with one real input the PLS reduction has no effect.
    """
    from smt.surrogate_models import GEKPLS
    Xd = np.c_[x, np.ones_like(x)]
    m = GEKPLS(theta0=[0.01], design_space=np.array([[0, 0.037], [0, 0.037]]),
               extra_points=1, print_global=False)
    with _quiet():
        m.set_training_values(Xd, y)
        m.set_training_derivatives(Xd, g, 0)
        m.set_training_derivatives(Xd, np.zeros_like(x), 1)
        m.train()
    pad = lambda z: np.c_[np.atleast_1d(z), np.ones(np.size(z))]
    f = lambda z: m.predict_values(pad(z)).ravel()
    s = lambda z: np.sqrt(np.maximum(m.predict_variances(pad(z)).ravel(), 0))
    return f, s


def se_kernel(a, b, l):
    """Squared-exponential kernel and its derivative blocks.

    Returns cov(f(a), f(b)), cov(f(a), f'(b)), cov(f'(a), f(b)), cov(f'(a), f'(b)).
    """
    d = a[:, None] - b[None, :]
    e = np.exp(-0.5 * d**2 / l**2)
    return e, e * d / l**2, -e * d / l**2, e * (1 / l**2 - d**2 / l**4)


def _chol_solver(L):
    return lambda v: np.linalg.solve(L.T, np.linalg.solve(L, v))


class GEKPartial:
    """Gradient co-Kriging with a linear trend: values at ``x``, gradients at ``xg``.

    The full value-derivative covariance is used, the trend is estimated by generalised least
    squares, the process variance is profiled out and the single length scale is found by
    maximum likelihood. A nugget of 1e-10 times the mean diagonal keeps the matrix positive definite.
    With ``xg = x`` this is the paper's "GEK + trend" model.
    """

    def __init__(self, x, y, xg, g, nug=1e-10):
        self.x, self.xg = np.asarray(x, float), np.asarray(xg, float)
        self.t = np.r_[y, g]
        self.nug = nug
        self.F = np.r_[np.c_[np.ones(self.x.size), self.x], np.c_[np.zeros(self.xg.size), np.ones(self.xg.size)]]
        r = minimize_scalar(self._nll, bounds=(np.log(1e-3), np.log(1.0)), method="bounded")
        self._setup(np.exp(r.x))

    def _full(self, l):
        ff = se_kernel(self.x, self.x, l)[0]
        fd = se_kernel(self.x, self.xg, l)[1]
        dd = se_kernel(self.xg, self.xg, l)[3]
        K = np.block([[ff, fd], [fd.T, dd]])
        m = K.shape[0]
        return K + self.nug * np.eye(m) * np.trace(K) / m

    def _nll(self, logl):
        try:
            L = np.linalg.cholesky(self._full(np.exp(logl)))
        except np.linalg.LinAlgError:
            return 1e10
        Ki = _chol_solver(L)
        beta = np.linalg.solve(self.F.T @ Ki(self.F), self.F.T @ Ki(self.t))
        r = self.t - self.F @ beta
        m = self.t.size
        return 0.5 * (m * np.log(r @ Ki(r) / m) + 2 * np.sum(np.log(np.diag(L))))

    def _setup(self, l):
        self.l = l
        Ki = _chol_solver(np.linalg.cholesky(self._full(l)))
        self.beta = np.linalg.solve(self.F.T @ Ki(self.F), self.F.T @ Ki(self.t))
        self.alpha = Ki(self.t - self.F @ self.beta)

    def predict(self, z):
        z = np.atleast_1d(z)
        k = np.c_[se_kernel(z, self.x, self.l)[0], se_kernel(z, self.xg, self.l)[1]]
        return self.beta[0] + self.beta[1] * z + k @ self.alpha

    def slope(self, z):
        z = np.atleast_1d(z)
        k = np.c_[se_kernel(z, self.x, self.l)[2], se_kernel(z, self.xg, self.l)[3]]
        return self.beta[1] + k @ self.alpha


class GEKTrend:
    """GEK + trend on values and gradients at the same points, with a predictive standard deviation."""

    def __init__(self, x, y, g, nug=1e-10):
        self.x, self.t, self.n, self.nug = np.asarray(x, float), np.r_[y, g], len(x), nug
        self.F = np.r_[np.c_[np.ones(self.n), self.x], np.c_[np.zeros(self.n), np.ones(self.n)]]
        res = minimize_scalar(self._nll, bounds=(np.log(1e-3), np.log(1.0)), method="bounded")
        self._setup(np.exp(res.x))

    def _full(self, l):
        Kff, Kfd, Kdf, Kdd = se_kernel(self.x, self.x, l)
        K = np.block([[Kff, Kfd], [Kdf, Kdd]])
        return K + self.nug * np.eye(2 * self.n) * np.trace(K) / (2 * self.n)

    def _gls(self, Ki):
        return np.linalg.solve(self.F.T @ Ki(self.F), self.F.T @ Ki(self.t))

    def _nll(self, logl):
        try:
            L = np.linalg.cholesky(self._full(np.exp(logl)))
        except np.linalg.LinAlgError:
            return 1e10
        Ki = _chol_solver(L)
        r = self.t - self.F @ self._gls(Ki)
        s2 = r @ Ki(r) / (2 * self.n)
        return 0.5 * (2 * self.n * np.log(s2) + 2 * np.sum(np.log(np.diag(L))))

    def _setup(self, l):
        self.l = l
        self.Ki = _chol_solver(np.linalg.cholesky(self._full(l)))
        self.beta = self._gls(self.Ki)
        r = self.t - self.F @ self.beta
        self.s2 = r @ self.Ki(r) / (2 * self.n)
        self.alpha = self.Ki(r)

    def _k(self, z):
        Kff, Kfd, _, _ = se_kernel(z, self.x, self.l)
        return np.c_[Kff, Kfd]

    def predict(self, z):
        z = np.atleast_1d(z)
        return self.beta[0] + self.beta[1] * z + self._k(z) @ self.alpha

    def std(self, z):
        z = np.atleast_1d(z)
        k = self._k(z)
        KiKt = self.Ki(k.T)
        v = 1 - np.einsum("ij,ji->i", k, KiKt)
        U = np.c_[np.ones(z.size), z].T - self.F.T @ KiKt
        A = self.F.T @ self.Ki(self.F)
        v = v + np.einsum("ij,ij->j", U, np.linalg.solve(A, U))
        return np.sqrt(np.maximum(self.s2 * v, 0))


def fit_gektrend(x, y, g):
    m = GEKTrend(x, y, g)
    return m.predict, m.std


# The four models of the paper: key -> (builder(x, y, g), uses gradients, label)
MODELS = {
    "OK": (lambda x, y, g: fit_ok(x, y), False, "Ordinary Kriging (OK)"),
    "UK": (lambda x, y, g: fit_uk(x, y), False, "Universal Kriging (UK)"),
    "GEK": (fit_gekpls, True, "GEK (GEKPLS)"),
    "GEKt": (fit_gektrend, True, "GEK + trend"),
}


# ---------------------------------------------------------------------------------------------
# Structure and aerodynamic loads for the one-mode ROM
# ---------------------------------------------------------------------------------------------
def morph_shape(xi, L):
    """Static tip-loaded cantilever shape (Eq. 1), xi from the clamp, equal to 1 at the leading edge."""
    xi = np.clip(xi, 0, L)
    return xi**2 * (3 * L - xi) / (2 * L**3)


def modal_properties(E_eff, rho, t, L):
    """Rayleigh-Ritz stiffness and mass per unit span for the morph shape."""
    EI = E_eff * t**3 / 12
    return dict(EI=EI, K=3 * EI / L**3, M=33 / 140 * rho * t * L)


def ramp_loads(npz_path):
    """Generalized force Q (N/m) and piston-theory damping c (N s/m^2) from one steady solution.

    The .npz holds the ramp-patch face centres C, area vectors A and face values p, rho, a.
    Faces with A_y < 0 are the flow side, the rest the underside; forces are projected vertically.
    """
    d = np.load(npz_path)
    C, A, p, rho, a = d["C"], d["A"], d["p"], d["rho"], d["a"]
    xfix = C[:, 0].max()
    L = xfix - C[:, 0].min()
    top = A[:, 1] < 0
    P = C[top][np.argsort(C[top, 0])][:, :2]
    surf_len = np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))
    span = np.linalg.norm(A[top], axis=1).sum() / surf_len
    phi = morph_shape(xfix - C[:, 0], L)
    ny = np.abs(A[:, 1]) / np.linalg.norm(A, axis=1)
    return dict(Q=-(p * A[:, 1] * phi).sum() / span,
                c_piston=(rho * a * phi**2 * ny * np.abs(A[:, 1])).sum() / span,
                surf_len=surf_len)


# ---------------------------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------------------------
COLORS = {"OK": "#eb6834", "UK": "#7a5cc4", "GEK": "#2a78d6", "GEKt": "#104281", "FSI": "#000000"}


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.dpi": 110,
    })
    return (4.9, 2.8)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
