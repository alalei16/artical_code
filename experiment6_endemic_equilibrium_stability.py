# -*- coding: utf-8 -*-
"""
Experiment 6 / 实验6
Local Stability of the Endemic Equilibrium
地方病平衡点的局部稳定性

Purpose
-------
1. Solve the positive endemic equilibrium separately at every (c_alpha, c_delta).
2. Construct the corrected full 6x6 Jacobian in the state order
       X = (x1, x2, P1, P2, F1, F2).
3. Verify the analytical Jacobian against a central finite-difference Jacobian.
4. Compute all six eigenvalues, the spectral abscissa, characteristic coefficients,
   the sixth-order Hurwitz matrix, and Delta_1,...,Delta_6.
5. Scan the (c_alpha, c_delta) plane and test the Routh-Hurwitz criterion.
6. Export timestamped PNG/EPS/PDF/CSV/TXT/JSON outputs without overwriting prior runs.

Important model convention
--------------------------
Risk perception is driven by geographical effective prevalence:
       dP_i/dt = sigma_i * (xbar_i - P_i),
so P_i* = xbar_i* at an endemic equilibrium.
The code differentiates the effective-prevalence denominators as well as their
numerators, following the manuscript's Appendix D.

Run
---
pip install numpy scipy matplotlib
python experiment6_endemic_equilibrium_stability.py

Quick test:
    set environment variable EXPERIMENT6_QUICK_TEST=1
or set QUICK_TEST_MODE=True below.

The default scan uses 21 c_alpha values and 13 c_delta values (273 points).
"""

# =============================================================================
# 0. Imports
# =============================================================================
import os
import csv
import json
import math
import time
import platform
import traceback
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.optimize import root, least_squares

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# =============================================================================
# 1. Centralized configuration
# 参数集中管理；基准参数与前五项实验保持一致。
# =============================================================================
BASE_PARAMS = {
    "N1": 12000.0,
    "N2": 8000.0,
    "beta1": 0.42,
    "beta2": 0.30,
    "gamma1": 0.15,
    "gamma2": 0.13,
    "sigma1": 0.35,
    "sigma2": 0.28,
    "KP": 0.25,
    "omega": 0.65,
    "alpha1": 0.20,
    "alpha2": 0.25,
    "delta1": 0.10,
    "delta2": 0.12,
    "q1": 0.18,
    "q2": 0.12,
    "eta1": 0.85,
    "eta2": 0.75,
}

# Main two-dimensional scan:
# alpha_i = c_alpha * alpha_i_baseline
# delta_i = c_delta * delta_i_baseline
C_ALPHA_VALUES = np.linspace(0.0, 2.0, 21).tolist()
C_DELTA_VALUES = [
    0.25, 0.40, 0.60, 0.80, 1.00, 1.25, 1.50,
    1.75, 2.00, 2.25, 2.50, 2.75, 3.00
]

# Set True only for a short code-path test; do not use quick-test results in the paper.
# 默认加密扫描，保留原 273 个节点；设置环境变量可单独复现原网格。
REFERENCE_GRID = os.environ.get("EXPERIMENT6_REFERENCE_GRID", "0") == "1"
QUICK_TEST_MODE = os.environ.get("EXPERIMENT6_QUICK_TEST", "0") == "1"

# CPU parallelization: every (c_alpha, c_delta) point is independent.
ENABLE_CPU_PARALLEL = True
MAX_WORKERS = min(8, os.cpu_count() or 1)

# Numerical tolerances.
INNER_FP_TOL = 1.0e-13
INNER_FP_MAX_ITER = 20000
EQUILIBRIUM_RESIDUAL_TOL = 1.0e-9
FD_STEP = 1.0e-6
FD_ABS_TOL = 2.0e-5
FD_REL_TOL = 2.0e-5
STABILITY_TOL = 1.0e-9
ROOT_MAXFEV = 4000
LEAST_SQUARES_MAX_NFEV = 4000

# Baseline checks against the already completed experiments.
R0_BASELINE_EXPECTED = 2.5784858826698214
R0_BASELINE_TOL = 2.0e-10
BASELINE_X_EXPECTED = np.array([0.6259253787264759, 0.5886903299987810])
BASELINE_Z_EXPECTED = np.array([0.6235272507926007, 0.5952915705320192])
BASELINE_AB_EXPECTED = np.array([0.1307649563216131, 0.0897555004223312])

# A reliable positive-equilibrium starting guess; all scan points are solved afresh.
BASELINE_ROOT_GUESS = np.array([0.6259253787264759, 0.5886903299987810])

PLOT_FONT_REQUESTED = "Times New Roman"
PLOT_DPI = 600
FIGURE_SIZE = (11.7, 5.0)

LOG_HANDLE = None


# =============================================================================
# 2. Logging and output helpers
# =============================================================================
def log(message):
    global LOG_HANDLE
    line = str(message)
    print(line, flush=True)
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(line + "\n")
        LOG_HANDLE.flush()


def timestamp_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def json_safe(obj):
    """Convert NumPy values and complex eigenvalues to strict JSON-safe objects."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(np.real(obj)), "imag": float(np.imag(obj))}
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def configure_plot_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    active = PLOT_FONT_REQUESTED if PLOT_FONT_REQUESTED in installed else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [active],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 9.0,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "grid.color": "0.78",
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.edgecolor": "none",
        "savefig.transparent": True,
        "savefig.bbox": "tight",
    })
    return active


# =============================================================================
# 3. Parameter construction and R0
# =============================================================================
def parameters_for_multipliers(c_alpha, c_delta):
    p = dict(BASE_PARAMS)
    p["alpha1"] = BASE_PARAMS["alpha1"] * float(c_alpha)
    p["alpha2"] = BASE_PARAMS["alpha2"] * float(c_alpha)
    p["delta1"] = BASE_PARAMS["delta1"] * float(c_delta)
    p["delta2"] = BASE_PARAMS["delta2"] * float(c_delta)
    return p


def compute_R0(p):
    q1, q2 = p["q1"], p["q2"]
    Pi0 = np.array([[1.0 - q1, q1], [q2, 1.0 - q2]], dtype=float)
    N = np.array([p["N1"], p["N2"]], dtype=float)
    Ngeo0 = Pi0.T @ N
    A = (
        Pi0
        @ np.diag([p["beta1"], p["beta2"]])
        @ np.diag(1.0 / Ngeo0)
        @ Pi0.T
        @ np.diag(N)
    )
    K = A @ np.diag([1.0 / p["gamma1"], 1.0 / p["gamma2"]])
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def lower_bounds_contraction_and_mu(p):
    """
    Implements the manuscript's sufficient lower mobility bounds, contraction
    estimate L, and the original lower-bound existence index mu_lb.
    These are sufficient conditions, not necessary conditions.
    """
    N1, N2 = p["N1"], p["N2"]
    q1, q2 = p["q1"], p["q2"]
    eta1, eta2 = p["eta1"], p["eta2"]
    alpha1, alpha2 = p["alpha1"], p["alpha2"]
    delta1, delta2 = p["delta1"], p["delta2"]
    KP, omega = p["KP"], p["omega"]

    theta_max = 1.0 / (KP + 1.0)
    a_lb = q1 * (
        1.0 - eta1 * delta1 * theta_max /
        (delta1 + alpha1 * eta1 * theta_max)
    )
    b_lb = q2 * (
        1.0 - eta2 * delta2 * theta_max /
        (delta2 + alpha2 * eta2 * theta_max)
    )

    C1 = N2 * (q2 + 1.0 - a_lb) / (N1 * (1.0 - q1) ** 2)
    C2 = N1 * (1.0 - b_lb + q1) / (N2 * (1.0 - q2) ** 2)

    contraction_L = max(
        q1 * eta1 / KP * (omega * C1 + (1.0 - omega) * C2),
        q2 * eta2 / KP * ((1.0 - omega) * C1 + omega * C2),
    )

    X_lb = np.array([
        [(1.0 - q1) * N1 / (N1 + q2 * N2),
         b_lb * N2 / (N1 + q2 * N2)],
        [a_lb * N1 / (q1 * N1 + N2),
         (1.0 - q2) * N2 / (q1 * N1 + N2)],
    ], dtype=float)

    L_lb = np.array([
        [(1.0 - q1) * p["beta1"], a_lb * p["beta2"]],
        [b_lb * p["beta1"], (1.0 - q2) * p["beta2"]],
    ], dtype=float)

    A_lb = L_lb @ X_lb
    Dgamma_inv_A = np.diag([
        1.0 / p["gamma1"], 1.0 / p["gamma2"]
    ]) @ A_lb
    mu_lb = float(np.max(np.abs(np.linalg.eigvals(Dgamma_inv_A))))

    return {
        "a_lower": float(a_lb),
        "b_lower": float(b_lb),
        "C1": float(C1),
        "C2": float(C2),
        "contraction_L": float(contraction_L),
        "X_lb": X_lb,
        "L_lb": L_lb,
        "A_lb": A_lb,
        "mu_lb": mu_lb,
        "inner_unique_sufficient": bool(contraction_L < 1.0),
        "endemic_existence_sufficient": bool(
            contraction_L < 1.0 and mu_lb > 1.0
        ),
    }


# =============================================================================
# 4. Model functions
# State order: X = (x1, x2, P1, P2, F1, F2)
# =============================================================================
def phi(P, p):
    return P / (p["KP"] + P)


def risk_weight_matrix(p):
    w = p["omega"]
    return np.array([[w, 1.0 - w], [1.0 - w, w]], dtype=float)


def theta_from_P(P, p):
    return risk_weight_matrix(p) @ phi(P, p)


def effective_prevalence(pi12, pi21, x, p):
    N1, N2 = p["N1"], p["N2"]
    n1 = (1.0 - pi12) * N1 + pi21 * N2
    n2 = pi12 * N1 + (1.0 - pi21) * N2
    z1 = ((1.0 - pi12) * N1 * x[0] + pi21 * N2 * x[1]) / n1
    z2 = (pi12 * N1 * x[0] + (1.0 - pi21) * N2 * x[1]) / n2
    return np.array([z1, z2], dtype=float), np.array([n1, n2], dtype=float)


def equilibrium_mobility_map(ab, x, p):
    """
    At equilibrium P=z and
       F_i = alpha_i eta_i Theta_i / (delta_i + alpha_i eta_i Theta_i).
    Substituting F_i into pi_i=q_i[1-eta_i(1-F_i)Theta_i] gives this map.
    """
    a, b = float(ab[0]), float(ab[1])
    z, _ = effective_prevalence(a, b, x, p)
    theta = theta_from_P(z, p)

    r1_eq = (
        p["eta1"] * p["delta1"] * theta[0] /
        (p["delta1"] + p["alpha1"] * p["eta1"] * theta[0])
    )
    r2_eq = (
        p["eta2"] * p["delta2"] * theta[1] /
        (p["delta2"] + p["alpha2"] * p["eta2"] * theta[1])
    )
    return np.array([
        p["q1"] * (1.0 - r1_eq),
        p["q2"] * (1.0 - r2_eq),
    ], dtype=float)


def solve_inner_mobility_fixed_point(x, p):
    ab = np.array([p["q1"], p["q2"]], dtype=float)
    for iteration in range(1, INNER_FP_MAX_ITER + 1):
        ab_new = equilibrium_mobility_map(ab, x, p)
        if np.max(np.abs(ab_new - ab)) < INNER_FP_TOL:
            return ab_new, iteration, True
        ab = ab_new
    return ab, INNER_FP_MAX_ITER, False


def reduced_endemic_equations(x, p):
    ab, _, converged = solve_inner_mobility_fixed_point(x, p)
    if not converged:
        raise RuntimeError("Inner mobility fixed point did not converge.")
    a, b = ab
    z, _ = effective_prevalence(a, b, x, p)
    Pi = np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=float)
    lam = Pi @ np.diag([p["beta1"], p["beta2"]]) @ z
    gamma = np.array([p["gamma1"], p["gamma2"]])
    # Manuscript convention: H_i = gamma_i*x_i - (1-x_i)*lambda_i.
    return gamma * x - (1.0 - x) * lam


def solve_endemic_equilibrium(p, initial_guess=None):
    """
    Every parameter point is solved afresh. The previous equilibrium is not
    reused as a fixed equilibrium while parameters change.
    """
    if initial_guess is None:
        initial_guess = BASELINE_ROOT_GUESS.copy()
    initial_guess = np.clip(
        np.asarray(initial_guess, dtype=float), 1.0e-8, 1.0 - 1.0e-8
    )

    sol = root(
        lambda xx: reduced_endemic_equations(xx, p),
        initial_guess,
        method="hybr",
        options={"xtol": 1.0e-12, "maxfev": ROOT_MAXFEV},
    )
    x_star = np.asarray(sol.x, dtype=float)
    residual = np.linalg.norm(reduced_endemic_equations(x_star, p))

    root_valid = (
        np.all(np.isfinite(x_star))
        and np.all(x_star > 1.0e-9)
        and np.all(x_star < 1.0 - 1.0e-9)
        and residual <= EQUILIBRIUM_RESIDUAL_TOL
    )

    if not root_valid:
        ls = least_squares(
            lambda xx: reduced_endemic_equations(xx, p),
            initial_guess,
            bounds=(
                np.array([1.0e-10, 1.0e-10]),
                np.array([1.0 - 1.0e-10, 1.0 - 1.0e-10]),
            ),
            xtol=1.0e-13,
            ftol=1.0e-13,
            gtol=1.0e-13,
            max_nfev=LEAST_SQUARES_MAX_NFEV,
        )
        x_star = np.asarray(ls.x, dtype=float)
        residual = np.linalg.norm(reduced_endemic_equations(x_star, p))
        solver_success = bool(ls.success)
        solver_nfev = int(ls.nfev)
        solver_message = str(ls.message)
    else:
        solver_success = bool(sol.success)
        solver_nfev = int(getattr(sol, "nfev", 0))
        solver_message = str(sol.message)

    if (
        not np.all(np.isfinite(x_star))
        or np.any(x_star <= 0.0)
        or np.any(x_star >= 1.0)
        or residual > EQUILIBRIUM_RESIDUAL_TOL
    ):
        raise RuntimeError(
            f"Positive endemic equilibrium not resolved: x={x_star}, "
            f"residual={residual:.3e}, root_message={sol.message}"
        )

    ab, inner_iterations, inner_converged = solve_inner_mobility_fixed_point(
        x_star, p
    )
    if not inner_converged:
        raise RuntimeError("Inner mobility fixed point failed at the final root.")

    a, b = ab
    z_star, n_geo = effective_prevalence(a, b, x_star, p)
    theta_star = theta_from_P(z_star, p)

    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    F_star = (
        alpha * eta * theta_star /
        (delta + alpha * eta * theta_star)
    )

    X_star = np.r_[x_star, z_star, F_star]
    details = {
        "x_star": x_star,
        "P_star": z_star,
        "F_star": F_star,
        "a_star": float(a),
        "b_star": float(b),
        "theta_star": theta_star,
        "n_geo_star": n_geo,
        "inner_iterations": int(inner_iterations),
        "inner_converged": bool(inner_converged),
        "reduced_residual": float(residual),
        "solver_success": bool(solver_success),
        "solver_nfev": int(solver_nfev),
        "solver_message": solver_message,
    }
    return X_star, details


def full_ode_rhs(X, p):
    x = np.asarray(X[0:2], dtype=float)
    P = np.asarray(X[2:4], dtype=float)
    F = np.asarray(X[4:6], dtype=float)

    theta = theta_from_P(P, p)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    sigma = np.array([p["sigma1"], p["sigma2"]], dtype=float)

    r = eta * (1.0 - F) * theta
    pi12 = q[0] * (1.0 - r[0])
    pi21 = q[1] * (1.0 - r[1])

    z, _ = effective_prevalence(pi12, pi21, x, p)
    Pi = np.array([[1.0 - pi12, pi12], [pi21, 1.0 - pi21]])
    lam = Pi @ np.diag([p["beta1"], p["beta2"]]) @ z

    dx = (1.0 - x) * lam - gamma * x
    dP = sigma * (z - P)
    dF = alpha * r - delta * F
    return np.r_[dx, dP, dF]


# =============================================================================
# 5. Full analytical 6x6 Jacobian (Appendix D)
# =============================================================================
def analytical_jacobian(X, p):
    x = np.asarray(X[0:2], dtype=float)
    P = np.asarray(X[2:4], dtype=float)
    F = np.asarray(X[4:6], dtype=float)

    N = np.array([p["N1"], p["N2"]], dtype=float)
    beta = np.array([p["beta1"], p["beta2"]], dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    sigma = np.array([p["sigma1"], p["sigma2"]], dtype=float)
    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)

    phi_prime = p["KP"] / (p["KP"] + P) ** 2
    W = risk_weight_matrix(p)
    G = W @ np.diag(phi_prime)
    theta = W @ phi(P, p)

    r = eta * (1.0 - F) * theta
    a = q[0] * (1.0 - r[0])
    b = q[1] * (1.0 - r[1])

    Pi = np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=float)
    z, n_geo = effective_prevalence(a, b, x, p)

    Dn_inv = np.diag(1.0 / n_geo)
    DN = np.diag(N)
    Dbeta = np.diag(beta)

    # X_x = partial xbar / partial x, with mobility held fixed.
    X_x = Dn_inv @ Pi.T @ DN

    # X_y = partial xbar / partial (a,b), including the derivative
    # of the geographical population denominators.
    X_y = np.array([
        [
            N[0] * (z[0] - x[0]) / n_geo[0],
            N[1] * (x[1] - z[0]) / n_geo[0],
        ],
        [
            N[0] * (x[0] - z[1]) / n_geo[1],
            N[1] * (z[1] - x[1]) / n_geo[1],
        ],
    ], dtype=float)

    # Derivatives of (a,b) with respect to P and F.
    ab_P = np.diag(-q * eta * (1.0 - F)) @ G
    ab_F = np.diag(q * eta * theta)

    X_P = X_y @ ab_P
    X_F = X_y @ ab_F

    # Derivative of lambda with respect to (a,b).
    dPi_da = np.array([[-1.0, 1.0], [0.0, 0.0]])
    dPi_db = np.array([[0.0, 0.0], [1.0, -1.0]])
    Lambda_y = np.column_stack([
        dPi_da @ Dbeta @ z + Pi @ Dbeta @ X_y[:, 0],
        dPi_db @ Dbeta @ z + Pi @ Dbeta @ X_y[:, 1],
    ])

    Lambda_x = Pi @ Dbeta @ X_x
    Lambda_P = Lambda_y @ ab_P
    Lambda_F = Lambda_y @ ab_F
    lam = Pi @ Dbeta @ z

    J_xx = (
        np.diag(1.0 - x) @ Lambda_x
        - np.diag(lam)
        - np.diag(gamma)
    )
    J_xP = np.diag(1.0 - x) @ Lambda_P
    J_xF = np.diag(1.0 - x) @ Lambda_F

    J_Px = np.diag(sigma) @ X_x
    J_PP = np.diag(sigma) @ (X_P - np.eye(2))
    J_PF = np.diag(sigma) @ X_F

    J_Fx = np.zeros((2, 2), dtype=float)
    J_FP = np.diag(alpha) @ np.diag(eta * (1.0 - F)) @ G
    J_FF = -np.diag(delta + alpha * eta * theta)

    J = np.block([
        [J_xx, J_xP, J_xF],
        [J_Px, J_PP, J_PF],
        [J_Fx, J_FP, J_FF],
    ])
    return J


def central_difference_jacobian(fun, X):
    X = np.asarray(X, dtype=float)
    n = len(X)
    J = np.zeros((n, n), dtype=float)
    for j in range(n):
        h = FD_STEP * max(1.0, abs(float(X[j])))
        e = np.zeros(n, dtype=float)
        e[j] = h
        J[:, j] = (fun(X + e) - fun(X - e)) / (2.0 * h)
    return J


# =============================================================================
# 6. Reduced-system local Jacobian diagnostic (Appendix C)
# This is a local diagnostic at x*, not a regional P-matrix certificate.
# =============================================================================
def reduced_jacobian_at_equilibrium(x, p):
    ab, _, converged = solve_inner_mobility_fixed_point(x, p)
    if not converged:
        raise RuntimeError("Inner fixed point failed in reduced Jacobian diagnostic.")
    a, b = ab
    z, n_geo = effective_prevalence(a, b, x, p)

    N = np.array([p["N1"], p["N2"]], dtype=float)
    beta = np.array([p["beta1"], p["beta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)

    phi_prime = p["KP"] / (p["KP"] + z) ** 2
    G = risk_weight_matrix(p) @ np.diag(phi_prime)
    theta = theta_from_P(z, p)
    Pi = np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=float)

    X_x = np.diag(1.0 / n_geo) @ Pi.T @ np.diag(N)
    X_y = np.array([
        [
            N[0] * (z[0] - x[0]) / n_geo[0],
            N[1] * (x[1] - z[0]) / n_geo[0],
        ],
        [
            N[0] * (x[0] - z[1]) / n_geo[1],
            N[1] * (z[1] - x[1]) / n_geo[1],
        ],
    ], dtype=float)

    m_prime = -q * eta * delta ** 2 / (
        delta + alpha * eta * theta
    ) ** 2
    T_y = np.diag(m_prime) @ G @ X_y
    T_x = np.diag(m_prime) @ G @ X_x
    y_x = np.linalg.solve(np.eye(2) - T_y, T_x)

    Z_total_x = X_x + X_y @ y_x

    Dbeta = np.diag(beta)
    dPi_da = np.array([[-1.0, 1.0], [0.0, 0.0]])
    dPi_db = np.array([[0.0, 0.0], [1.0, -1.0]])
    Lambda_y = np.column_stack([
        dPi_da @ Dbeta @ z + Pi @ Dbeta @ X_y[:, 0],
        dPi_db @ Dbeta @ z + Pi @ Dbeta @ X_y[:, 1],
    ])
    Lambda_x_fixed = Pi @ Dbeta @ X_x
    Lambda_total_x = Lambda_x_fixed + Lambda_y @ y_x

    lam = Pi @ Dbeta @ z
    J_H = (
        np.diag(gamma + lam)
        - np.diag(1.0 - x) @ Lambda_total_x
    )
    return J_H


def reduced_H_for_fd(x, p):
    ab, _, converged = solve_inner_mobility_fixed_point(x, p)
    if not converged:
        raise RuntimeError("Inner fixed point failed in reduced H finite difference.")
    a, b = ab
    z, _ = effective_prevalence(a, b, x, p)
    Pi = np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=float)
    lam = Pi @ np.diag([p["beta1"], p["beta2"]]) @ z
    gamma = np.array([p["gamma1"], p["gamma2"]])
    return gamma * x - (1.0 - x) * lam


# =============================================================================
# 7. Characteristic polynomial and Routh-Hurwitz determinants
# =============================================================================
def compute_hurwitz_data(J):
    coeff = np.real_if_close(np.poly(J), tol=1000).real.astype(float)
    c = coeff[1:]
    H = np.zeros((6, 6), dtype=float)

    # Sixth-order Hurwitz matrix corresponding to
    # s^6 + c1*s^5 + c2*s^4 + ... + c6.
    for i in range(6):
        for j in range(6):
            k = 2 * j - i + 1
            if k == 0:
                H[i, j] = 1.0
            elif 1 <= k <= 6:
                H[i, j] = c[k - 1]

    deltas = np.array([
        np.linalg.det(H[:k, :k]) for k in range(1, 7)
    ], dtype=float)
    signs_logs = [
        {
            "sign": float(np.linalg.slogdet(H[:k, :k])[0]),
            "log_abs_det": float(np.linalg.slogdet(H[:k, :k])[1]),
        }
        for k in range(1, 7)
    ]
    return coeff, H, deltas, signs_logs


# =============================================================================
# 8. One independent parameter point
# =============================================================================
def solve_one_parameter_point(task):
    c_alpha, c_delta = task
    p = parameters_for_multipliers(c_alpha, c_delta)
    theory = lower_bounds_contraction_and_mu(p)

    X_star, eq = solve_endemic_equilibrium(p, BASELINE_ROOT_GUESS)
    rhs_residual = full_ode_rhs(X_star, p)
    full_residual_norm = float(np.linalg.norm(rhs_residual, ord=np.inf))

    J = analytical_jacobian(X_star, p)
    J_fd = central_difference_jacobian(
        lambda xx: full_ode_rhs(xx, p), X_star
    )
    fd_abs_error = float(np.max(np.abs(J - J_fd)))
    fd_rel_error = float(
        np.linalg.norm(J - J_fd, ord=np.inf) /
        max(1.0, np.linalg.norm(J, ord=np.inf))
    )

    eig = np.linalg.eigvals(J)
    eig = sorted(eig, key=lambda z: (float(np.real(z)), float(np.imag(z))))
    eig = np.asarray(eig, dtype=complex)
    spectral_abscissa = float(np.max(eig.real))

    coeff, H, deltas, signs_logs = compute_hurwitz_data(J)
    stable_by_eigenvalues = bool(np.all(eig.real < -STABILITY_TOL))
    stable_by_hurwitz = bool(np.all(deltas > 0.0))
    stability_consistent = bool(stable_by_eigenvalues == stable_by_hurwitz)

    J_H = reduced_jacobian_at_equilibrium(eq["x_star"], p)
    local_p11 = float(J_H[0, 0])
    local_p22 = float(J_H[1, 1])
    local_pdet = float(np.linalg.det(J_H))
    local_p_matrix_at_equilibrium = bool(
        local_p11 > 0.0 and local_p22 > 0.0 and local_pdet > 0.0
    )

    row = {
        "c_alpha": float(c_alpha),
        "c_delta": float(c_delta),
        "alpha1": p["alpha1"],
        "alpha2": p["alpha2"],
        "delta1": p["delta1"],
        "delta2": p["delta2"],
        "R0": compute_R0(p),
        "x1_star": float(eq["x_star"][0]),
        "x2_star": float(eq["x_star"][1]),
        "P1_star": float(eq["P_star"][0]),
        "P2_star": float(eq["P_star"][1]),
        "F1_star": float(eq["F_star"][0]),
        "F2_star": float(eq["F_star"][1]),
        "pi12_star": float(eq["a_star"]),
        "pi21_star": float(eq["b_star"]),
        "theta12_star": float(eq["theta_star"][0]),
        "theta21_star": float(eq["theta_star"][1]),
        "Ngeo1_star": float(eq["n_geo_star"][0]),
        "Ngeo2_star": float(eq["n_geo_star"][1]),
        "inner_iterations": int(eq["inner_iterations"]),
        "inner_converged": bool(eq["inner_converged"]),
        "reduced_equilibrium_residual": float(eq["reduced_residual"]),
        "full_ode_residual_inf": full_residual_norm,
        "solver_success": bool(eq["solver_success"]),
        "solver_nfev": int(eq["solver_nfev"]),
        "a_lower": theory["a_lower"],
        "b_lower": theory["b_lower"],
        "contraction_L": theory["contraction_L"],
        "mu_lb": theory["mu_lb"],
        "inner_unique_sufficient": theory["inner_unique_sufficient"],
        "endemic_existence_sufficient": theory["endemic_existence_sufficient"],
        "spectral_abscissa": spectral_abscissa,
        "max_eigenvalue_real_part": float(np.max(eig.real)),
        "max_abs_eigenvalue_imag_part": float(np.max(np.abs(eig.imag))),
        "stable_by_eigenvalues": stable_by_eigenvalues,
        "stable_by_hurwitz": stable_by_hurwitz,
        "stability_consistent": stability_consistent,
        "max_jacobian_fd_abs_error": fd_abs_error,
        "max_jacobian_fd_relative_error": fd_rel_error,
        "local_JH_11": local_p11,
        "local_JH_22": local_p22,
        "local_JH_determinant": local_pdet,
        "local_P_matrix_at_equilibrium": local_p_matrix_at_equilibrium,
    }

    for k in range(6):
        row[f"lambda{k+1}_real"] = float(eig[k].real)
        row[f"lambda{k+1}_imag"] = float(eig[k].imag)
        row[f"c{k+1}"] = float(coeff[k + 1])
        row[f"Delta{k+1}"] = float(deltas[k])
        row[f"Delta{k+1}_sign"] = int(signs_logs[k]["sign"])
        row[f"Delta{k+1}_log_abs"] = float(signs_logs[k]["log_abs_det"])

    eigen_rows = []
    for k, value in enumerate(eig, start=1):
        eigen_rows.append({
            "c_alpha": float(c_alpha),
            "c_delta": float(c_delta),
            "eigenvalue_index_sorted_by_real_part": int(k),
            "real_part": float(value.real),
            "imaginary_part": float(value.imag),
            "modulus": float(abs(value)),
            "spectral_abscissa": spectral_abscissa,
            "stable_by_eigenvalues": stable_by_eigenvalues,
        })

    details = {
        "parameters": p,
        "equilibrium": eq,
        "state_vector": X_star,
        "jacobian": J,
        "finite_difference_jacobian": J_fd,
        "characteristic_coefficients": coeff,
        "hurwitz_matrix": H,
        "hurwitz_determinants": deltas,
        "eigenvalues": eig,
        "local_reduced_jacobian": J_H,
        "theory": theory,
    }
    return {"ok": True, "row": row, "eigen_rows": eigen_rows, "details": details}


# =============================================================================
# 9. Representative multistart checks
# These are numerical branch checks, not a proof of global uniqueness.
# =============================================================================
def multistart_positive_roots(p):
    starts = [
        np.array([0.6259, 0.5887]),
        np.array([0.20, 0.20]),
        np.array([0.40, 0.40]),
        np.array([0.80, 0.80]),
        np.array([0.90, 0.10]),
        np.array([0.10, 0.90]),
        np.array([0.60, 0.30]),
    ]
    roots_found = []
    records = []
    for start in starts:
        try:
            sol = root(
                lambda xx: reduced_endemic_equations(xx, p),
                start,
                method="hybr",
                options={"xtol": 1.0e-11, "maxfev": ROOT_MAXFEV},
            )
            xx = np.asarray(sol.x, dtype=float)
            residual = float(np.linalg.norm(reduced_endemic_equations(xx, p)))
            is_positive = bool(
                np.all(np.isfinite(xx))
                and np.all(xx > 1.0e-6)
                and np.all(xx < 1.0 - 1.0e-6)
                and residual < EQUILIBRIUM_RESIDUAL_TOL
            )
            if is_positive and not any(
                np.linalg.norm(xx - old) < 1.0e-6 for old in roots_found
            ):
                roots_found.append(xx)
            records.append({
                "initial_guess": start,
                "converged_positive_root": is_positive,
                "root": xx,
                "residual": residual,
                "solver_message": str(sol.message),
            })
        except Exception as exc:
            records.append({
                "initial_guess": start,
                "converged_positive_root": False,
                "root": None,
                "residual": None,
                "solver_message": str(exc),
            })

    return roots_found, records


# =============================================================================
# 10. Figure 6
# =============================================================================
def make_figure6(scan_rows, representative_details, output_dir):
    configure_plot_font()
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE)

    # Panel A: spectral abscissa versus fatigue accumulation multiplier,
    # holding the fatigue-recovery multiplier at its baseline value.
    baseline_delta_rows = [
        r for r in scan_rows if abs(r["c_delta"] - 1.0) < 1.0e-12
    ]
    baseline_delta_rows.sort(key=lambda r: r["c_alpha"])
    ax = axes[0]
    ax.plot(
        [r["c_alpha"] for r in baseline_delta_rows],
        [r["spectral_abscissa"] for r in baseline_delta_rows],
        marker="o",
        markersize=3.2,
        markevery=max(1, len(baseline_delta_rows) // 20),
        linewidth=1.25,
        label=r"$c_\delta=1$",
    )
    ax.axhline(0.0, linestyle="--", linewidth=0.9)
    ax.axvline(1.0, linestyle=":", linewidth=0.9)
    ax.set_xlabel(r"Fatigue accumulation multiplier $c_\alpha$")
    ax.set_ylabel(r"Spectral abscissa $s(J)=\max_k \Re(\lambda_k)$")
    ax.set_title("(A) Spectral abscissa along the fatigue scan")
    ax.grid(True, linewidth=0.45, alpha=0.55)
    ax.legend(frameon=False)

    # Panel B: complex-plane eigenvalue locations for representative cases.
    ax = axes[1]
    markers = ["o", "s", "^", "D", "v"]
    for (label, item), marker in zip(representative_details.items(), markers):
        eig = item["details"]["eigenvalues"]
        ax.scatter(
            eig.real,
            eig.imag,
            marker=marker,
            s=27,
            label=label,
        )
    ax.axvline(0.0, linestyle="--", linewidth=0.9)
    ax.axhline(0.0, linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"Real part $\Re(\lambda)$")
    ax.set_ylabel(r"Imaginary part $\Im(\lambda)$")
    ax.set_title("(B) Eigenvalue spectrum at representative parameter sets")
    ax.grid(True, linewidth=0.45, alpha=0.55)
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Local stability of the endemic equilibrium", y=1.02)
    fig.tight_layout()

    for extension in ("png", "eps", "pdf"):
        path = output_dir / f"experiment6_endemic_equilibrium_stability.{extension}"
        if extension == "png":
            fig.savefig(path, dpi=PLOT_DPI, transparent=True)
        else:
            fig.savefig(path, transparent=True)
    plt.close(fig)


# =============================================================================
# 11. Main execution
# =============================================================================
def main():
    global LOG_HANDLE

    if QUICK_TEST_MODE:
        c_alpha_values = [0.0, 1.0, 2.0]
        c_delta_values = [0.25, 1.0, 3.0]
    elif REFERENCE_GRID:
        c_alpha_values = list(C_ALPHA_VALUES)
        c_delta_values = list(C_DELTA_VALUES)
    else:
        c_alpha_values = np.linspace(0.0, 2.0, 81).tolist()
        # 网格步长为 0.05，先按两位小数规范化再与原节点合并。
        dense_delta = np.round(np.linspace(0.25, 3.0, 56), 2)
        c_delta_values = np.union1d(dense_delta, C_DELTA_VALUES).tolist()

    tasks = [
        (float(ca), float(cd))
        for ca in c_alpha_values
        for cd in c_delta_values
    ]

    timestamp = timestamp_now()
    result_root = (
        Path(__file__).resolve().parent
        / "result"
        / "experiment6_endemic_equilibrium_stability"
    )
    result_root.mkdir(parents=True, exist_ok=True)
    output_dir = result_root / f"run_{timestamp}"
    output_dir.mkdir(parents=False, exist_ok=False)

    log_path = output_dir / f"experiment6_{timestamp}_run_log.txt"
    LOG_HANDLE = open(log_path, "w", encoding="utf-8")

    start_time = time.time()
    try:
        log("=" * 88)
        log("Experiment 6: Local Stability of the Endemic Equilibrium")
        log(f"Timestamp: {timestamp}")
        log(f"Output directory: {output_dir}")
        log(f"Parameter points: {len(tasks)}")
        log(f"CPU parallel: {ENABLE_CPU_PARALLEL}")
        log(f"Workers requested: {MAX_WORKERS}")
        log(f"Quick test mode: {QUICK_TEST_MODE}")
        log("State order: (x1, x2, P1, P2, F1, F2)")
        log("Risk perception uses geographical effective prevalence xbar.")
        log("=" * 88)

        results = []
        if ENABLE_CPU_PARALLEL and len(tasks) > 1:
            workers = min(MAX_WORKERS, len(tasks))
            log(f"Starting independent parameter points with {workers} workers.")
            context = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=context
            ) as executor:
                futures = {
                    executor.submit(solve_one_parameter_point, task): task
                    for task in tasks
                }
                completed = 0
                for future in as_completed(futures):
                    task = futures[future]
                    completed += 1
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        log(
                            f"FAILED point c_alpha={task[0]}, c_delta={task[1]}: "
                            f"{exc}"
                        )
                        results.append({
                            "ok": False,
                            "task": task,
                            "error": traceback.format_exc(),
                        })
                    if completed % 10 == 0 or completed == len(tasks):
                        log(f"Progress: {completed}/{len(tasks)}")
        else:
            for index, task in enumerate(tasks, start=1):
                try:
                    results.append(solve_one_parameter_point(task))
                except Exception:
                    results.append({
                        "ok": False,
                        "task": task,
                        "error": traceback.format_exc(),
                    })
                if index % 10 == 0 or index == len(tasks):
                    log(f"Progress: {index}/{len(tasks)}")

        failures = [r for r in results if not r.get("ok", False)]
        successful = [r for r in results if r.get("ok", False)]
        if failures:
            log(f"ERROR: {len(failures)} parameter points failed.")
            raise RuntimeError(
                f"{len(failures)} parameter points failed; see run log."
            )

        scan_rows = [r["row"] for r in successful]
        eigen_rows = [
            er for r in successful for er in r["eigen_rows"]
        ]
        scan_rows.sort(key=lambda r: (r["c_alpha"], r["c_delta"]))
        eigen_rows.sort(
            key=lambda r: (
                r["c_alpha"], r["c_delta"],
                r["eigenvalue_index_sorted_by_real_part"]
            )
        )

        # Representative points are selected from the actual scan grid.
        representative_specs = [
            ("No fatigue (c_alpha=0, c_delta=1)", 0.0, 1.0),
            ("Baseline (c_alpha=1, c_delta=1)", 1.0, 1.0),
            ("High fatigue (c_alpha=2, c_delta=1)", 2.0, 1.0),
            ("Slow recovery (c_alpha=1, c_delta=0.25)", 1.0, 0.25),
            ("Fast recovery (c_alpha=1, c_delta=3)", 1.0, 3.0),
        ]
        representative_details = {}
        representative_rows = []
        for label, ca, cd in representative_specs:
            match = next(
                r for r in successful
                if abs(r["row"]["c_alpha"] - ca) < 1.0e-12
                and abs(r["row"]["c_delta"] - cd) < 1.0e-12
            )
            representative_details[label] = match
            row = dict(match["row"])
            row["case_label"] = label
            representative_rows.append(row)

        # Multistart branch checks at the representative parameter sets.
        multistart_results = []
        for label, ca, cd in representative_specs:
            p = parameters_for_multipliers(ca, cd)
            roots_found, records = multistart_positive_roots(p)
            multistart_results.append({
                "case_label": label,
                "c_alpha": ca,
                "c_delta": cd,
                "distinct_positive_roots_found": len(roots_found),
                "positive_roots": roots_found,
                "starts": records,
                "interpretation": (
                    "Numerical multistart branch check only; it is not a "
                    "regional proof of global uniqueness."
                ),
            })

        # Baseline matrices and detailed diagnostics.
        baseline = representative_details["Baseline (c_alpha=1, c_delta=1)"]
        baseline_details = baseline["details"]
        baseline_J = baseline_details["jacobian"]
        baseline_H = baseline_details["hurwitz_matrix"]
        baseline_delta = baseline_details["hurwitz_determinants"]
        baseline_coeff = baseline_details["characteristic_coefficients"]
        baseline_eig = baseline_details["eigenvalues"]
        baseline_state = baseline_details["state_vector"]
        baseline_p = baseline_details["parameters"]
        baseline_JH = baseline_details["local_reduced_jacobian"]

        # Independent finite-difference verification of the reduced 2D Jacobian.
        reduced_JH_fd = central_difference_jacobian(
            lambda xx: reduced_H_for_fd(xx, baseline_p),
            baseline_details["equilibrium"]["x_star"],
        )
        reduced_JH_fd_error = float(
            np.max(np.abs(baseline_JH - reduced_JH_fd))
        )

        # Global scan summaries.
        s_values = np.array([r["spectral_abscissa"] for r in scan_rows])
        L_values = np.array([r["contraction_L"] for r in scan_rows])
        mu_values = np.array([r["mu_lb"] for r in scan_rows])
        fd_abs_values = np.array([
            r["max_jacobian_fd_abs_error"] for r in scan_rows
        ])
        fd_rel_values = np.array([
            r["max_jacobian_fd_relative_error"] for r in scan_rows
        ])
        residual_values = np.array([
            r["full_ode_residual_inf"] for r in scan_rows
        ])

        stable_eig_count = sum(r["stable_by_eigenvalues"] for r in scan_rows)
        stable_rh_count = sum(r["stable_by_hurwitz"] for r in scan_rows)
        consistency_count = sum(r["stability_consistent"] for r in scan_rows)
        local_p_count = sum(
            r["local_P_matrix_at_equilibrium"] for r in scan_rows
        )

        checks = []
        def add_check(name, passed, detail):
            checks.append({
                "check": name,
                "passed": bool(passed),
                "detail": str(detail),
            })

        add_check(
            "Expected number of alpha-delta parameter points",
            len(scan_rows) == len(tasks),
            f"observed={len(scan_rows)}, expected={len(tasks)}",
        )
        add_check(
            "Every parameter point has a positive endemic equilibrium",
            all(
                r["x1_star"] > 0.0 and r["x2_star"] > 0.0
                and r["x1_star"] < 1.0 and r["x2_star"] < 1.0
                for r in scan_rows
            ),
            f"positive equilibria={len(scan_rows)}",
        )
        add_check(
            "All full six-dimensional equilibrium residuals are small",
            float(np.max(residual_values)) <= EQUILIBRIUM_RESIDUAL_TOL,
            f"maximum infinity-norm residual={np.max(residual_values):.3e}",
        )
        add_check(
            "Inner mobility fixed point is unique by the contraction bound",
            bool(np.all(L_values < 1.0)),
            f"L range=[{np.min(L_values):.6f}, {np.max(L_values):.6f}]",
        )
        add_check(
            "Sufficient endemic-equilibrium existence condition holds",
            bool(np.all(mu_values > 1.0)),
            f"mu_lb range=[{np.min(mu_values):.6f}, {np.max(mu_values):.6f}]",
        )
        add_check(
            "Baseline R0 reproduces Experiment 1",
            abs(compute_R0(BASE_PARAMS) - R0_BASELINE_EXPECTED) < R0_BASELINE_TOL,
            f"R0={compute_R0(BASE_PARAMS):.12f}",
        )
        add_check(
            "Baseline endemic equilibrium reproduces Experiment 5",
            np.max(np.abs(
                baseline_details["equilibrium"]["x_star"] - BASELINE_X_EXPECTED
            )) < 2.0e-8,
            f"x*={baseline_details['equilibrium']['x_star']}",
        )
        add_check(
            "Baseline geographical effective prevalence reproduces Experiment 5",
            np.max(np.abs(
                baseline_details["equilibrium"]["P_star"] - BASELINE_Z_EXPECTED
            )) < 2.0e-8,
            f"P*=xbar*={baseline_details['equilibrium']['P_star']}",
        )
        add_check(
            "Baseline equilibrium mobility fractions reproduce Experiment 5",
            np.max(np.abs(np.array([
                baseline_details["equilibrium"]["a_star"],
                baseline_details["equilibrium"]["b_star"],
            ]) - BASELINE_AB_EXPECTED)) < 2.0e-8,
            f"(pi12*,pi21*)=({baseline_details['equilibrium']['a_star']:.12f},"
            f"{baseline_details['equilibrium']['b_star']:.12f})",
        )
        add_check(
            "Analytical 6x6 Jacobian agrees with central finite differences",
            float(np.max(fd_abs_values)) <= FD_ABS_TOL
            and float(np.max(fd_rel_values)) <= FD_REL_TOL,
            f"max_abs={np.max(fd_abs_values):.3e}, "
            f"max_rel={np.max(fd_rel_values):.3e}",
        )
        add_check(
            "Routh-Hurwitz and eigenvalue stability classifications agree",
            consistency_count == len(scan_rows),
            f"consistent={consistency_count}/{len(scan_rows)}",
        )
        add_check(
            "Theorem 3.6 Routh-Hurwitz inequalities are positive at stable points",
            stable_rh_count == stable_eig_count,
            f"stable_by_eigenvalues={stable_eig_count}, "
            f"stable_by_Hurwitz={stable_rh_count}",
        )
        add_check(
            "Local reduced Jacobian is a P-matrix at every computed equilibrium",
            local_p_count == len(scan_rows),
            f"local P-matrix diagnostics={local_p_count}/{len(scan_rows)}",
        )
        add_check(
            "Reduced 2x2 Jacobian formula agrees with finite differences at baseline",
            reduced_JH_fd_error <= FD_ABS_TOL,
            f"max_abs_error={reduced_JH_fd_error:.3e}",
        )
        add_check(
            "Representative multistart checks find one distinct positive branch",
            all(m["distinct_positive_roots_found"] == 1 for m in multistart_results),
            "; ".join(
                f"{m['case_label']}: {m['distinct_positive_roots_found']}"
                for m in multistart_results
            ),
        )

        # Figure 6 and tabular exports.
        make_figure6(scan_rows, representative_details, output_dir)

        write_csv(output_dir / "equilibrium_stability_scan.csv", scan_rows)
        write_csv(output_dir / "eigenvalues_long.csv", eigen_rows)
        write_csv(output_dir / "representative_cases.csv", representative_rows)

        jacobian_rows = []
        for i in range(6):
            row = {"state_equation": f"row_{i+1}"}
            for j in range(6):
                row[f"state_variable_{j+1}"] = float(baseline_J[i, j])
            jacobian_rows.append(row)
        write_csv(output_dir / "baseline_6x6_jacobian.csv", jacobian_rows)

        hurwitz_rows = []
        for i in range(6):
            row = {"hurwitz_row": i + 1}
            for j in range(6):
                row[f"column_{j+1}"] = float(baseline_H[i, j])
            hurwitz_rows.append(row)
        write_csv(output_dir / "baseline_hurwitz_matrix.csv", hurwitz_rows)

        delta_rows = [{
            "baseline_case": "c_alpha=1, c_delta=1",
            "characteristic_coefficient": f"c{k+1}",
            "coefficient_value": float(baseline_coeff[k+1]),
            "hurwitz_determinant": f"Delta{k+1}",
            "hurwitz_determinant_value": float(baseline_delta[k]),
            "positive": bool(baseline_delta[k] > 0.0),
        } for k in range(6)]
        write_csv(output_dir / "baseline_hurwitz_determinants.csv", delta_rows)

        # Parameter and execution record.
        parameter_lines = [
            "Experiment 6: Local Stability of the Endemic Equilibrium",
            f"Timestamp: {timestamp}",
            "",
            "Baseline parameters:",
        ]
        parameter_lines.extend(
            f"{key} = {value}" for key, value in BASE_PARAMS.items()
        )
        parameter_lines += [
            "",
            "Scan definition:",
            "alpha_i = c_alpha * alpha_i_baseline",
            "delta_i = c_delta * delta_i_baseline",
            f"c_alpha values = {c_alpha_values}",
            f"c_delta values = {c_delta_values}",
            f"Number of scan points = {len(tasks)}",
            "",
            "Numerical conventions:",
            "State order = (x1, x2, P1, P2, F1, F2)",
            "Risk perception uses geographical effective prevalence xbar.",
            "At equilibrium: P*=xbar*.",
            "At equilibrium: F_i*=alpha_i*eta_i*Theta_i*/(delta_i+alpha_i*eta_i*Theta_i*).",
            "Every alpha-delta point is solved afresh using the reduced 2D endemic equations.",
            "The full analytical 6x6 Jacobian is checked by central finite differences.",
            "Theorem 3.6 is checked using all six Routh-Hurwitz determinants.",
            "",
            "Caution:",
            "The local P-matrix test in the scan is evaluated at the computed equilibrium only.",
            "It is not a regional P-matrix certificate on the entire comparison rectangle.",
            "Multistart checks are numerical branch diagnostics, not proofs of global uniqueness.",
            "Failure of a Hurwitz inequality alone is not proof of a Hopf bifurcation.",
        ]
        with open(output_dir / "parameters_and_methods.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(parameter_lines) + "\n")

        validation_lines = [
            "Experiment 6 Validation Report",
            "=" * 88,
            f"Timestamp: {timestamp}",
            f"Automatic checks: {sum(c['passed'] for c in checks)}/{len(checks)}",
            "",
            "[Checks]",
        ]
        for check in checks:
            validation_lines.append(
                f"{'PASS' if check['passed'] else 'FAIL'} | "
                f"{check['check']} | {check['detail']}"
            )
        validation_lines += [
            "",
            "[Scan summary]",
            f"Parameter points: {len(scan_rows)}",
            f"Stable by eigenvalues: {stable_eig_count}/{len(scan_rows)}",
            f"Stable by Routh-Hurwitz: {stable_rh_count}/{len(scan_rows)}",
            f"Stability classifications consistent: {consistency_count}/{len(scan_rows)}",
            f"Spectral abscissa range: [{np.min(s_values):.12e}, {np.max(s_values):.12e}]",
            f"Contraction L range: [{np.min(L_values):.12f}, {np.max(L_values):.12f}]",
            f"mu_lb range: [{np.min(mu_values):.12f}, {np.max(mu_values):.12f}]",
            f"Maximum full equilibrium residual: {np.max(residual_values):.3e}",
            f"Maximum Jacobian FD absolute error: {np.max(fd_abs_values):.3e}",
            f"Maximum Jacobian FD relative error: {np.max(fd_rel_values):.3e}",
            f"Baseline reduced-Jacobian FD error: {reduced_JH_fd_error:.3e}",
            "",
            "[Scientific interpretation]",
            "A negative spectral abscissa means all six eigenvalues have negative real parts.",
            "Positive Delta_1,...,Delta_6 is equivalent to local exponential asymptotic stability.",
            "The P-matrix property of the reduced equilibrium map and dynamical local stability are distinct.",
            "If all scanned points are stable, report stability over the scanned domain only.",
            "Do not claim global stability for all admissible parameters from a finite numerical scan.",
            "Do not claim a Hopf bifurcation unless a simple imaginary pair, transversality, and nondegeneracy are verified.",
        ]
        with open(output_dir / "validation_report.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(validation_lines) + "\n")

        summary = {
            "experiment": "Experiment 6: Local Stability of the Endemic Equilibrium",
            "timestamp": timestamp,
            "scan_design": {
                "c_alpha_values": c_alpha_values,
                "c_delta_values": c_delta_values,
                "number_of_parameter_points": len(tasks),
                "parameter_scaling": {
                    "alpha_i": "c_alpha * baseline alpha_i",
                    "delta_i": "c_delta * baseline delta_i",
                },
                "quick_test_mode": QUICK_TEST_MODE,
            },
            "baseline": {
                "parameters": baseline_p,
                "state_vector_order": ["x1", "x2", "P1", "P2", "F1", "F2"],
                "state_vector": baseline_state,
                "equilibrium": baseline_details["equilibrium"],
                "jacobian": baseline_J,
                "finite_difference_jacobian": baseline_details["finite_difference_jacobian"],
                "max_jacobian_fd_abs_error": float(np.max(np.abs(
                    baseline_J - baseline_details["finite_difference_jacobian"]
                ))),
                "local_reduced_jacobian": baseline_JH,
                "local_reduced_jacobian_fd_error": reduced_JH_fd_error,
                "eigenvalues": baseline_eig,
                "spectral_abscissa": float(np.max(baseline_eig.real)),
                "characteristic_coefficients": baseline_coeff,
                "hurwitz_matrix": baseline_H,
                "hurwitz_determinants": baseline_delta,
                "stable_by_eigenvalues": bool(np.all(baseline_eig.real < -STABILITY_TOL)),
                "stable_by_hurwitz": bool(np.all(baseline_delta > 0.0)),
            },
            "parameter_scan_summary": {
                "number_of_points": len(scan_rows),
                "stable_by_eigenvalues": stable_eig_count,
                "stable_by_hurwitz": stable_rh_count,
                "stability_consistency_count": consistency_count,
                "local_P_matrix_at_equilibrium_count": local_p_count,
                "spectral_abscissa_min": float(np.min(s_values)),
                "spectral_abscissa_max": float(np.max(s_values)),
                "contraction_L_min": float(np.min(L_values)),
                "contraction_L_max": float(np.max(L_values)),
                "mu_lb_min": float(np.min(mu_values)),
                "mu_lb_max": float(np.max(mu_values)),
                "max_full_equilibrium_residual": float(np.max(residual_values)),
                "max_jacobian_fd_abs_error": float(np.max(fd_abs_values)),
                "max_jacobian_fd_relative_error": float(np.max(fd_rel_values)),
            },
            "representative_cases": {
                label: {
                    "scan_row": item["row"],
                    "eigenvalues": item["details"]["eigenvalues"],
                    "jacobian": item["details"]["jacobian"],
                    "hurwitz_determinants": item["details"]["hurwitz_determinants"],
                }
                for label, item in representative_details.items()
            },
            "multistart_branch_checks": multistart_results,
            "automatic_checks": checks,
            "checks_passed": int(sum(c["passed"] for c in checks)),
            "checks_total": int(len(checks)),
            "scan_rows": scan_rows,
            "eigenvalue_rows": eigen_rows,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "matplotlib": matplotlib.__version__,
                "plot_font_active": configure_plot_font(),
                "cpu_count": os.cpu_count(),
                "workers_requested": MAX_WORKERS,
                "cpu_parallel_enabled": ENABLE_CPU_PARALLEL,
            },
        }

        with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(json_safe(summary), f, indent=2, ensure_ascii=False, allow_nan=False)

        elapsed = time.time() - start_time
        log("-" * 88)
        log(f"Checks passed: {sum(c['passed'] for c in checks)}/{len(checks)}")
        log(f"Stable parameter points: {stable_eig_count}/{len(scan_rows)}")
        log(f"Spectral abscissa range: [{np.min(s_values):.6e}, {np.max(s_values):.6e}]")
        log(f"Maximum Jacobian FD error: {np.max(fd_abs_values):.3e}")
        log(f"Elapsed time: {elapsed:.2f} s")
        log(f"Results saved to: {output_dir}")
        log("=" * 88)

        if not all(c["passed"] for c in checks):
            raise RuntimeError(
                "One or more automatic checks failed. Inspect validation_report.txt."
            )

    finally:
        if LOG_HANDLE is not None:
            LOG_HANDLE.close()
            LOG_HANDLE = None


if __name__ == "__main__":
    mp.freeze_support()
    main()
