# -*- coding: utf-8 -*-
"""
实验4：瞬态 Mobility Rebound 及其临界机制
Experiment 4: Transient Mobility Rebound Mechanism

研究目的：
1. 使用完整六维 ODE，而不是人为指定 Theta(t)，生成三种风险变化情景：
   A. 路线感知风险上升；
   B. 路线感知风险近似稳定；
   C. 路线感知风险下降。
2. 验证 Theorem 3.5 的瞬态出行反弹判据：
       dot(pi_ij) = q_i * eta_i * B_i(t)
       A_i(t) = alpha_i * eta_i * Theta_ij(t)^2 - dot(Theta_ij)
       B_i(t) = (1-F_i)A_i - delta_i F_i Theta_ij
       dot(pi_ij)>0 iff A_i>0 and F_i<F_i^crit.
3. 区分 Fatigue-driven mobility rebound 与 Risk-relaxation-driven mobility recovery。
4. 用 dense-output 中心有限差分、区间积分和端点抑制指数核验解析公式。

模型约定：
- 状态变量 X=(x1,x2,P1,P2,F1,F2)。
- x_i：居民感染率；xbar_i：地理区域有效感染率。
- dP_i/dt = sigma_i*(xbar_i-P_i)。
- Theta_12 = omega*phi(P1)+(1-omega)*phi(P2)。
- Theta_21 = (1-omega)*phi(P1)+omega*phi(P2)。
- r_ij = eta_i*(1-F_i)*Theta_ij。
- pi_ij = q_i*(1-r_ij)。
- dF_i/dt = alpha_i*r_ij-delta_i*F_i。
- lambda_i = sum_j pi_ij*beta_j*xbar_j。
- dx_i/dt = (1-x_i)*lambda_i-gamma_i*x_i。

运行：
    pip install numpy scipy matplotlib
    python experiment4_transient_mobility_rebound.py

设计说明：
- 三个情景的 ODE 积分相互独立，使用 ProcessPoolExecutor 并行。
- 单条 ODE 轨迹内部严格按时间顺序积分，不做无意义并行。
- 2x2 小矩阵使用稠密运算。
- 输出带时间戳，不覆盖历史结果。
"""

# =============================================================================
# 0. Imports and centralized settings
# =============================================================================
import os
import csv
import json
import time
import math
import platform
import traceback
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# =============================================================================
# 1. Baseline parameters: keep consistent with Experiments 1-3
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

# CPU parallelization: three independent scenario integrations
ENABLE_CPU_PARALLEL = True
MAX_WORKERS = 3

# ODE accuracy and time grid
T_START = 0.0
T_END = 80.0
N_TIME_POINTS = 2001
ODE_METHOD = "DOP853"
ODE_RTOL = 1.0e-10
ODE_ATOL = 1.0e-12
ODE_MAX_STEP = 0.05
INNER_FP_TOL = 1.0e-13
INNER_FP_MAX_ITER = 20000
OUTER_RESIDUAL_TOL = 1.0e-10
ROOT_MAX_NFEV = 1200

# Verification settings
CLASSIFICATION_WINDOW = 10.0
RISK_STABLE_TOL = 5.0e-4
MIN_EVENT_DURATION = 0.50
FINITE_DIFFERENCE_STEP = 1.0e-3
FD_PI_ACCEPTANCE_TOL = 2.0e-5
IDENTITY_ACCEPTANCE_TOL = 1.0e-10
INTEGRAL_ACCEPTANCE_TOL = 2.0e-5

# Plot settings
PLOT_DPI = 600
PLOT_FONT_REQUESTED = "Times New Roman"
PLOT_WINDOW_END = 25.0

# Initial conditions are set below after computing the baseline equilibrium.
# They are not arbitrary Theta(t) inputs: all Theta trajectories are generated
# by the full six-dimensional ODE.
SCENARIO_DESCRIPTIONS = {
    "A": "Rising perceived route risk",
    "B": "Approximately stable perceived route risk",
    "C": "Declining perceived route risk",
}

LOG_HANDLE = None


# =============================================================================
# 2. Logging, formatting, and plotting font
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


def configure_plot_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    active = PLOT_FONT_REQUESTED if PLOT_FONT_REQUESTED in installed else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [active],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "savefig.transparent": True,
        "savefig.bbox": "tight",
    })
    return active


# =============================================================================
# 3. Parameter validation and equilibrium helpers
# =============================================================================
def validate_parameters(p):
    if p["N1"] <= 0.0 or p["N2"] <= 0.0:
        raise ValueError("N1 and N2 must be positive.")
    for key in (
        "beta1", "beta2", "gamma1", "gamma2", "sigma1", "sigma2",
        "KP", "alpha1", "alpha2", "delta1", "delta2",
        "q1", "q2", "eta1", "eta2",
    ):
        if p[key] <= 0.0:
            raise ValueError(f"{key} must be positive.")
    if not (0.0 < p["q1"] < 1.0 and 0.0 < p["q2"] < 1.0):
        raise ValueError("q1 and q2 must lie in (0,1).")
    if not (0.0 < p["eta1"] <= 1.0 and 0.0 < p["eta2"] <= 1.0):
        raise ValueError("eta1 and eta2 must lie in (0,1].")
    if not (0.0 <= p["omega"] <= 1.0):
        raise ValueError("omega must lie in [0,1].")


def phi(v, kp):
    return v / (kp + v)


def phi_prime(v, kp):
    return kp / (kp + v) ** 2


def effective_prevalence(a, b, x, p):
    x1, x2 = float(x[0]), float(x[1])
    n1, n2 = p["N1"], p["N2"]
    d1 = (1.0 - a) * n1 + b * n2
    d2 = a * n1 + (1.0 - b) * n2
    if d1 <= 0.0 or d2 <= 0.0:
        raise FloatingPointError("A geographical population denominator is non-positive.")
    z1 = ((1.0 - a) * n1 * x1 + b * n2 * x2) / d1
    z2 = (a * n1 * x1 + (1.0 - b) * n2 * x2) / d2
    return np.array([z1, z2], dtype=float)


def route_risk_from_values(v, p):
    v1, v2 = float(v[0]), float(v[1])
    w, kp = p["omega"], p["KP"]
    return np.array([
        w * phi(v1, kp) + (1.0 - w) * phi(v2, kp),
        (1.0 - w) * phi(v1, kp) + w * phi(v2, kp),
    ], dtype=float)


def mobility_response(theta, q, eta, delta, alpha):
    denominator = delta + alpha * eta * theta
    return q * (1.0 - eta * delta * theta / denominator)


def mobility_map(y, x, p):
    z = effective_prevalence(y[0], y[1], x, p)
    theta = route_risk_from_values(z, p)
    return np.array([
        mobility_response(theta[0], p["q1"], p["eta1"], p["delta1"], p["alpha1"]),
        mobility_response(theta[1], p["q2"], p["eta2"], p["delta2"], p["alpha2"]),
    ], dtype=float)


def solve_inner_fixed_point(x, p):
    y = np.array([0.5 * p["q1"], 0.5 * p["q2"]], dtype=float)
    for iteration in range(1, INNER_FP_MAX_ITER + 1):
        y_new = mobility_map(y, x, p)
        step = float(np.linalg.norm(y_new - y, ord=np.inf))
        y = y_new
        if step <= INNER_FP_TOL:
            residual = float(np.linalg.norm(mobility_map(y, x, p) - y, ord=np.inf))
            return y, iteration, residual, True
    residual = float(np.linalg.norm(mobility_map(y, x, p) - y, ord=np.inf))
    return y, INNER_FP_MAX_ITER, residual, False


def infection_matrix(y, p):
    a, b = float(y[0]), float(y[1])
    return np.array([
        [(1.0 - a) * p["beta1"], a * p["beta2"]],
        [b * p["beta1"], (1.0 - b) * p["beta2"]],
    ], dtype=float)


def reduced_equilibrium(x, p, return_aux=False):
    y, iterations, fp_residual, fp_ok = solve_inner_fixed_point(x, p)
    z = effective_prevalence(y[0], y[1], x, p)
    lam = infection_matrix(y, p) @ z
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    x = np.asarray(x, dtype=float)
    H = gamma * x - (1.0 - x) * lam
    if return_aux:
        return H, {
            "y": y, "z": z, "lambda": lam,
            "inner_iterations": iterations,
            "inner_residual": fp_residual,
            "inner_converged": fp_ok,
        }
    return H


def contraction_constant(p):
    theta_max = 1.0 / (p["KP"] + 1.0)
    a_lower = mobility_response(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_lower = mobility_response(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    c1 = p["N2"] * (p["q2"] + 1.0 - a_lower) / (
        p["N1"] * (1.0 - p["q1"]) ** 2
    )
    c2 = p["N1"] * (1.0 - b_lower + p["q1"]) / (
        p["N2"] * (1.0 - p["q2"]) ** 2
    )
    l1 = p["q1"] * p["eta1"] / p["KP"] * (
        p["omega"] * c1 + (1.0 - p["omega"]) * c2
    )
    l2 = p["q2"] * p["eta2"] / p["KP"] * (
        (1.0 - p["omega"]) * c1 + p["omega"] * c2
    )
    return float(max(l1, l2))


def solve_baseline_equilibrium(p):
    validate_parameters(p)
    x0 = np.array([0.60, 0.55], dtype=float)
    result = least_squares(
        lambda x: reduced_equilibrium(x, p),
        x0,
        bounds=(np.array([1.0e-10, 1.0e-10]),
                np.array([1.0 - 1.0e-10, 1.0 - 1.0e-10])),
        xtol=1.0e-13, ftol=1.0e-13, gtol=1.0e-13,
        max_nfev=ROOT_MAX_NFEV, x_scale="jac",
    )
    x = np.asarray(result.x, dtype=float)
    H, aux = reduced_equilibrium(x, p, return_aux=True)
    residual = float(np.linalg.norm(H, ord=np.inf))
    if residual > OUTER_RESIDUAL_TOL or not aux["inner_converged"]:
        raise RuntimeError(
            f"Baseline equilibrium failed: residual={residual:.3e}, "
            f"inner={aux['inner_residual']:.3e}"
        )
    z = aux["z"]
    theta = route_risk_from_values(z, p)
    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    F = alpha * eta * theta / (delta + alpha * eta * theta)
    return {
        "x": x, "z": z, "P": z.copy(), "theta": theta,
        "y": aux["y"], "F": F, "lambda": aux["lambda"],
        "residual": residual, "inner_residual": aux["inner_residual"],
        "inner_iterations": aux["inner_iterations"],
        "inner_converged": aux["inner_converged"],
    }


# =============================================================================
# 4. Full six-dimensional ODE
# =============================================================================
def state_components(Y, p):
    x = np.asarray(Y[0:2], dtype=float)
    P = np.asarray(Y[2:4], dtype=float)
    F = np.asarray(Y[4:6], dtype=float)

    theta = route_risk_from_values(P, p)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    r = eta * (1.0 - F) * theta
    pi = q * (1.0 - r)

    z = effective_prevalence(pi[0], pi[1], x, p)
    lam = infection_matrix(pi, p) @ z
    return {
        "x": x, "P": P, "F": F, "z": z,
        "Theta": theta, "r": r, "pi": pi, "lambda": lam,
    }


def full_ode_rhs(t, Y, p):
    s = state_components(Y, p)
    x, P, F = s["x"], s["P"], s["F"]
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    sigma = np.array([p["sigma1"], p["sigma2"]], dtype=float)
    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)

    dx = (1.0 - x) * s["lambda"] - gamma * x
    dP = sigma * (s["z"] - P)
    dF = alpha * s["r"] - delta * F
    return np.concatenate([dx, dP, dF])


def mobility_from_state_matrix(Y, p):
    """从 dense-output 状态矩阵计算 pi，Y的形状为(6,n)。"""
    P = Y[2:4, :]
    F = Y[4:6, :]
    w, kp = p["omega"], p["KP"]
    phi1 = P[0] / (kp + P[0])
    phi2 = P[1] / (kp + P[1])
    theta = np.vstack([
        w * phi1 + (1.0 - w) * phi2,
        (1.0 - w) * phi1 + w * phi2,
    ])
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)[:, None]
    q = np.array([p["q1"], p["q2"]], dtype=float)[:, None]
    r = eta * (1.0 - F) * theta
    return q * (1.0 - r)


# =============================================================================
# 5. Scenario construction
# =============================================================================
def construct_scenarios(eq):
    xstar, zstar = eq["x"], eq["z"]
    # A: perceived risk initially lags behind a relatively high current prevalence.
    yA = np.concatenate([
        np.array([0.72, 0.62]),
        np.array([0.25, 0.25]),
        np.array([0.05, 0.05]),
    ])
    # B: start at endemic x and P, but with lower fatigue; risk initially changes
    # very slowly while fatigue accumulates.
    yB = np.concatenate([
        xstar.copy(),
        zstar.copy(),
        np.array([0.10, 0.10]),
    ])
    # C: perceived risk initially exceeds current geographical prevalence;
    # fatigue is slightly above its current balance and is therefore declining.
    yC = np.concatenate([
        xstar.copy(),
        np.minimum(zstar + 0.18, 0.95),
        np.array([0.57, 0.55]),
    ])
    return {
        "A": yA,
        "B": yB,
        "C": yC,
    }


# =============================================================================
# 6. Analytic diagnostics and one independent scenario integration
# =============================================================================
def longest_true_interval(mask, t):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"exists": False, "start": None, "end": None, "duration": 0.0}
    splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    best = max(splits, key=len)
    start, end = int(best[0]), int(best[-1])
    dt = float(np.median(np.diff(t)))
    return {
        "exists": True,
        "start": float(t[start]),
        "end": float(t[end]),
        "duration": float(t[end] - t[start] + dt),
    }


def integrate_one_scenario(task):
    name, y0, p = task
    t_eval = np.linspace(T_START, T_END, N_TIME_POINTS)
    sol = solve_ivp(
        fun=lambda t, y: full_ode_rhs(t, y, p),
        t_span=(T_START, T_END),
        y0=np.asarray(y0, dtype=float),
        method=ODE_METHOD,
        t_eval=t_eval,
        dense_output=True,
        rtol=ODE_RTOL,
        atol=ODE_ATOL,
        max_step=ODE_MAX_STEP,
    )
    if not sol.success or sol.sol is None:
        raise RuntimeError(f"Scenario {name} ODE integration failed: {sol.message}")

    t = sol.t
    Y = sol.y
    n = len(t)
    comps = [state_components(Y[:, k], p) for k in range(n)]

    xbar = np.array([c["z"] for c in comps], dtype=float).T
    theta = np.array([c["Theta"] for c in comps], dtype=float).T
    r = np.array([c["r"] for c in comps], dtype=float).T
    pi = np.array([c["pi"] for c in comps], dtype=float).T
    lam = np.array([c["lambda"] for c in comps], dtype=float).T

    dY = np.array([full_ode_rhs(t[k], Y[:, k], p) for k in range(n)], dtype=float).T
    dP = dY[2:4, :]
    dF = dY[4:6, :]

    pp = p["KP"] / (p["KP"] + Y[2:4, :]) ** 2
    dtheta = np.vstack([
        p["omega"] * pp[0] * dP[0] + (1.0 - p["omega"]) * pp[1] * dP[1],
        (1.0 - p["omega"]) * pp[0] * dP[0] + p["omega"] * pp[1] * dP[1],
    ])

    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)[:, None]
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)[:, None]
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)[:, None]
    q = np.array([p["q1"], p["q2"]], dtype=float)[:, None]
    F = Y[4:6, :]

    Acrit = alpha * eta * theta ** 2 - dtheta
    Fcrit = np.full_like(Acrit, np.nan)
    valid_A = Acrit > 0.0
    Fcrit[valid_A] = Acrit[valid_A] / (
        Acrit[valid_A] + (delta * theta)[valid_A]
    )
    Bfun = (1.0 - F) * Acrit - delta * F * theta

    dpi_from_B = q * eta * Bfun
    dpi_chain = q * eta * (theta * dF - (1.0 - F) * dtheta)

    # Dense-output central finite difference of pi(t).
    h = FINITE_DIFFERENCE_STEP
    interior = (t > h) & (t < T_END - h)
    Y_plus = sol.sol(t[interior] + h)
    Y_minus = sol.sol(t[interior] - h)
    pi_plus = mobility_from_state_matrix(Y_plus, p)
    pi_minus = mobility_from_state_matrix(Y_minus, p)
    dpi_fd = (pi_plus - pi_minus) / (2.0 * h)
    fd_error = float(np.max(np.abs(dpi_fd - dpi_from_B[:, interior])))

    # Critical-threshold equivalence: B>0 iff A>0 and F<Fcrit.
    criterion = np.zeros_like(Bfun, dtype=bool)
    criterion[valid_A] = F[valid_A] < Fcrit[valid_A]
    away_from_zero = np.abs(Bfun) > 1.0e-10
    criterion_error_count = int(np.count_nonzero(
        (Bfun[away_from_zero] > 0.0) != criterion[away_from_zero]
    ))

    # Scenario-specific rebound mechanisms.
    fatigue_driven = (dtheta > 0.0) & (dF > 0.0) & (Bfun > 0.0) & criterion
    stable_risk_fatigue_driven = (
        (np.abs(dtheta) < RISK_STABLE_TOL) &
        (dF > 0.0) & (Bfun > 0.0) & criterion
    )
    risk_relaxation_recovery = (
        (dtheta < 0.0) & (dF < 0.0) & (Bfun > 0.0)
    )

    events = {}
    for i in range(2):
        events[f"fatigue_driven_patch{i+1}"] = longest_true_interval(
            fatigue_driven[i], t
        )
        events[f"stable_risk_fatigue_driven_patch{i+1}"] = longest_true_interval(
            stable_risk_fatigue_driven[i], t
        )
        events[f"risk_relaxation_recovery_patch{i+1}"] = longest_true_interval(
            risk_relaxation_recovery[i], t
        )

    # Three planned scenario classifications are based on the full ODE trajectory.
    class_mask = t <= CLASSIFICATION_WINDOW
    if name == "A":
        risk_class_pass = bool(np.all(dtheta[:, class_mask] > 0.0))
        event_pass = all(
            events[f"fatigue_driven_patch{i+1}"]["duration"] >= MIN_EVENT_DURATION
            for i in range(2)
        )
    elif name == "B":
        risk_class_pass = bool(np.max(np.abs(dtheta[:, class_mask])) < RISK_STABLE_TOL)
        event_pass = all(
            events[f"stable_risk_fatigue_driven_patch{i+1}"]["duration"] >= MIN_EVENT_DURATION
            for i in range(2)
        )
    else:
        risk_class_pass = bool(np.all(dtheta[:, class_mask] < 0.0))
        event_pass = all(
            events[f"risk_relaxation_recovery_patch{i+1}"]["duration"] >= MIN_EVENT_DURATION
            for i in range(2)
        )

    # Integral identity and endpoint effective suppression index identity.
    interval_records = []
    for t1 in (5.0, 15.0, 30.0, 80.0):
        idx = t <= t1 + 1.0e-12
        for i in range(2):
            delta_pi = float(pi[i, idx][-1] - pi[i, idx][0])
            integrated_rate = float(np.trapezoid(dpi_from_B[i, idx], t[idx]))
            integral_error = abs(delta_pi - integrated_rate)
            endpoint_error = abs(
                delta_pi + q[i, 0] * (r[i, idx][-1] - r[i, idx][0])
            )
            interval_records.append({
                "scenario": name,
                "patch": i + 1,
                "t0": 0.0,
                "t1": t1,
                "delta_pi": delta_pi,
                "integral_qetaB": integrated_rate,
                "integral_error": integral_error,
                "endpoint_suppression_identity_error": endpoint_error,
            })

    # State feasibility checks.
    state_min = {
        "x": float(np.min(Y[0:2, :])),
        "P": float(np.min(Y[2:4, :])),
        "F": float(np.min(Y[4:6, :])),
        "xbar": float(np.min(xbar)),
        "pi": float(np.min(pi)),
    }
    state_max = {
        "x": float(np.max(Y[0:2, :])),
        "P": float(np.max(Y[2:4, :])),
        "F": float(np.max(Y[4:6, :])),
        "xbar": float(np.max(xbar)),
        "pi": float(np.max(pi)),
    }

    # Flat trajectory records: all key state and derived variables are retained.
    rows = []
    for k in range(n):
        rows.append({
            "scenario": name,
            "scenario_description": SCENARIO_DESCRIPTIONS[name],
            "time": float(t[k]),
            "x1": float(Y[0, k]), "x2": float(Y[1, k]),
            "xbar1": float(xbar[0, k]), "xbar2": float(xbar[1, k]),
            "P1": float(Y[2, k]), "P2": float(Y[3, k]),
            "F1": float(Y[4, k]), "F2": float(Y[5, k]),
            "Theta12": float(theta[0, k]), "Theta21": float(theta[1, k]),
            "dTheta12": float(dtheta[0, k]), "dTheta21": float(dtheta[1, k]),
            "Fcrit1": float(Fcrit[0, k]) if np.isfinite(Fcrit[0, k]) else np.nan,
            "Fcrit2": float(Fcrit[1, k]) if np.isfinite(Fcrit[1, k]) else np.nan,
            "A1": float(Acrit[0, k]), "A2": float(Acrit[1, k]),
            "B1": float(Bfun[0, k]), "B2": float(Bfun[1, k]),
            "dF1": float(dF[0, k]), "dF2": float(dF[1, k]),
            "r12": float(r[0, k]), "r21": float(r[1, k]),
            "pi12": float(pi[0, k]), "pi21": float(pi[1, k]),
            "dpi12_analytic": float(dpi_from_B[0, k]),
            "dpi21_analytic": float(dpi_from_B[1, k]),
            "lambda1": float(lam[0, k]), "lambda2": float(lam[1, k]),
        })

    first_window = class_mask
    initial = {
        "x0": Y[0:2, 0].tolist(),
        "P0": Y[2:4, 0].tolist(),
        "F0": Y[4:6, 0].tolist(),
        "Theta0": theta[:, 0].tolist(),
        "dTheta0": dtheta[:, 0].tolist(),
        "dF0": dF[:, 0].tolist(),
        "pi0": pi[:, 0].tolist(),
    }
    metrics = {
        "scenario": name,
        "description": SCENARIO_DESCRIPTIONS[name],
        "solver_success": bool(sol.success),
        "solver_message": str(sol.message),
        "initial_conditions": initial,
        "risk_classification_pass": risk_class_pass,
        "mechanism_event_pass": event_pass,
        "max_abs_dTheta_first_10_days": [
            float(np.max(np.abs(dtheta[i, first_window]))) for i in range(2)
        ],
        "min_dTheta_first_10_days": [
            float(np.min(dtheta[i, first_window])) for i in range(2)
        ],
        "max_dTheta_first_10_days": [
            float(np.max(dtheta[i, first_window])) for i in range(2)
        ],
        "events": events,
        "max_chain_identity_error": float(np.max(np.abs(dpi_from_B - dpi_chain))),
        "max_finite_difference_error": fd_error,
        "critical_threshold_mismatch_count": criterion_error_count,
        "state_min": state_min,
        "state_max": state_max,
        "pi_initial": pi[:, 0].tolist(),
        "pi_final": pi[:, -1].tolist(),
        "pi_max": np.max(pi, axis=1).tolist(),
        "pi_min": np.min(pi, axis=1).tolist(),
        "theta_final": theta[:, -1].tolist(),
        "F_final": Y[4:6, -1].tolist(),
        "max_abs_full_ode_rhs": float(np.max(np.abs(dY))),
    }

    return {
        "scenario": name,
        "t": t,
        "Y": Y,
        "theta": theta,
        "dtheta": dtheta,
        "Fcrit": Fcrit,
        "Acrit": Acrit,
        "B": Bfun,
        "dF": dF,
        "r": r,
        "pi": pi,
        "dpi": dpi_from_B,
        "rows": rows,
        "metrics": metrics,
        "interval_records": interval_records,
    }


# =============================================================================
# 7. Figure 4: four panels
# =============================================================================
def make_figure4(results, active_font, figure_stem):
    scenario_order = ["A", "B", "C"]
    result_map = {r["scenario"]: r for r in results}
    t_plot_end = PLOT_WINDOW_END

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0), constrained_layout=True)
    axA, axB, axC, axD = axes.ravel()

    # Panel A: representative route 1->2, actual fatigue vs critical fatigue.
    for name in scenario_order:
        r = result_map[name]
        t = r["t"]
        mask = t <= t_plot_end
        line, = axA.plot(
            t[mask], r["Y"][4, mask],
            label=f"{name}: actual F1",
            linewidth=1.5,
        )
        axA.plot(
            t[mask], r["Fcrit"][0, mask],
            color=line.get_color(), linestyle="--", linewidth=1.1,
            label=f"{name}: critical F1",
        )
    axA.text(
        0.02, 0.04, r"$F_1^{crit}$ is shown only where $A_1(t)>0$",
        transform=axA.transAxes, fontsize=6.5,
    )
    axA.set_title("(A) Actual and critical fatigue levels (route 1→2)")
    axA.set_xlabel("Time (days)")
    axA.set_ylabel("Fatigue level")
    axA.set_xlim(0.0, t_plot_end)
    axA.set_ylim(bottom=0.0)
    axA.grid(True, alpha=0.25)
    axA.legend(ncol=2, frameon=False)

    # Panel B: route risk and its derivative, for the representative route 1->2.
    axB_right = axB.twinx()
    for name in scenario_order:
        r = result_map[name]
        t = r["t"]
        mask = t <= t_plot_end
        line, = axB.plot(
            t[mask], r["theta"][0, mask],
            linewidth=1.5, label=f"{name}: Theta12",
        )
        axB_right.plot(
            t[mask], r["dtheta"][0, mask],
            color=line.get_color(), linestyle="--", linewidth=1.0,
            label=f"{name}: dTheta12/dt",
        )
    axB.set_title("(B) Perceived route risk and its rate of change")
    axB.set_xlabel("Time (days)")
    axB.set_ylabel("Perceived route risk")
    axB_right.set_ylabel(r"Perceived-risk derivative (day$^{-1}$)")
    axB.set_xlim(0.0, t_plot_end)
    axB.grid(True, alpha=0.25)
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB_right.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, ncol=2, frameon=False)

    # Panel C: both directions of mobility.
    for name in scenario_order:
        r = result_map[name]
        t = r["t"]
        mask = t <= t_plot_end
        line, = axC.plot(t[mask], r["pi"][0, mask], linewidth=1.5,
                         label=f"{name}: pi12")
        axC.plot(t[mask], r["pi"][1, mask], color=line.get_color(),
                 linestyle="--", linewidth=1.2, label=f"{name}: pi21")
    axC.set_title("(C) Time-dependent commuting proportions")
    axC.set_xlabel("Time (days)")
    axC.set_ylabel("Commuting proportion")
    axC.set_xlim(0.0, t_plot_end)
    axC.grid(True, alpha=0.25)
    axC.legend(ncol=2, frameon=False)

    # Panel D: B_i(t) and the zero line determine the sign of dot(pi_ij).
    for name in scenario_order:
        r = result_map[name]
        t = r["t"]
        mask = t <= t_plot_end
        line, = axD.plot(t[mask], r["B"][0, mask], linewidth=1.5,
                         label=f"{name}: B1")
        axD.plot(t[mask], r["B"][1, mask], color=line.get_color(),
                 linestyle="--", linewidth=1.2, label=f"{name}: B2")
    axD.axhline(0.0, linestyle=":", linewidth=1.2)
    axD.set_title("(D) Rebound indicator B_i(t)")
    axD.set_xlabel("Time (days)")
    axD.set_ylabel(r"$B_i(t)$ (day$^{-1}$)")
    axD.set_xlim(0.0, t_plot_end)
    axD.grid(True, alpha=0.25)
    axD.legend(ncol=2, frameon=False)

    fig.suptitle(
        "Transient Mobility Rebound",
        fontsize=11,
    )
    fig.savefig(str(figure_stem) + ".png", dpi=PLOT_DPI, transparent=True)
    fig.savefig(str(figure_stem) + ".pdf", transparent=True)
    fig.savefig(str(figure_stem) + ".eps", format="eps", transparent=True)
    plt.close(fig)


# =============================================================================
# 8. Output helpers and automatic checks
# =============================================================================
def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def build_interval_rows(results):
    return [row for r in results for row in r["interval_records"]]


def automatic_checks(results, baseline, interval_rows):
    checks = []
    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})

    add(
        "Baseline endemic equilibrium residual",
        baseline["residual"] <= OUTER_RESIDUAL_TOL,
        f"reduced={baseline['residual']:.3e}",
    )
    add(
        "Baseline inner mobility fixed point converged",
        baseline["inner_converged"] and baseline["inner_residual"] <= INNER_FP_TOL,
        f"residual={baseline['inner_residual']:.3e}",
    )
    add(
        "Baseline contraction condition L<1",
        contraction_constant(BASE_PARAMS) < 1.0,
        f"L={contraction_constant(BASE_PARAMS):.12f}",
    )

    solver_ok = all(r["metrics"]["solver_success"] for r in results)
    add("All three full six-dimensional ODE integrations succeeded",
        solver_ok, f"scenarios={len(results)}")

    feasible = True
    for r in results:
        m = r["metrics"]
        feasible &= (
            m["state_min"]["x"] >= -1.0e-9 and m["state_max"]["x"] <= 1.0 + 1.0e-9
            and m["state_min"]["P"] >= -1.0e-9 and m["state_max"]["P"] <= 1.0 + 1.0e-9
            and m["state_min"]["F"] >= -1.0e-9 and m["state_max"]["F"] <= 1.0 + 1.0e-9
            and m["state_min"]["xbar"] >= -1.0e-9 and m["state_max"]["xbar"] <= 1.0 + 1.0e-9
            and m["state_min"]["pi"] >= -1.0e-9
        )
    add("Biological feasibility of x, xbar, P, F and mobility",
        feasible, "all states remain in their admissible ranges")

    max_chain = max(r["metrics"]["max_chain_identity_error"] for r in results)
    add("Analytic identity dot(pi)=q*eta*B",
        max_chain <= IDENTITY_ACCEPTANCE_TOL,
        f"maximum chain-rule error={max_chain:.3e}")

    max_fd = max(r["metrics"]["max_finite_difference_error"] for r in results)
    add("Analytic mobility derivative agrees with dense-output central differences",
        max_fd <= FD_PI_ACCEPTANCE_TOL,
        f"maximum finite-difference error={max_fd:.3e}, tolerance={FD_PI_ACCEPTANCE_TOL:.1e}")

    mismatch = sum(r["metrics"]["critical_threshold_mismatch_count"] for r in results)
    add("Critical-fatigue threshold equivalence",
        mismatch == 0, f"mismatches away from numerical zero={mismatch}")

    for name, label in [
        ("A", "Rising-risk scenario with fatigue-driven rebound"),
        ("B", "Stable-risk scenario with fatigue-driven rebound"),
        ("C", "Falling-risk scenario with risk-relaxation recovery"),
    ]:
        r = next(item for item in results if item["scenario"] == name)
        add(f"{label}: risk-sign classification",
            r["metrics"]["risk_classification_pass"],
            f"first {CLASSIFICATION_WINDOW:g} days")
        add(f"{label}: required mechanism event",
            r["metrics"]["mechanism_event_pass"],
            "both commuting directions")

    max_integral_error = max(row["integral_error"] for row in interval_rows)
    max_endpoint_error = max(row["endpoint_suppression_identity_error"] for row in interval_rows)
    add("Finite-interval mobility change equals integrated analytic derivative",
        max_integral_error <= INTEGRAL_ACCEPTANCE_TOL,
        f"maximum integral error={max_integral_error:.3e}")
    add("Endpoint mobility-suppression identity",
        max_endpoint_error <= IDENTITY_ACCEPTANCE_TOL,
        f"maximum endpoint identity error={max_endpoint_error:.3e}")

    return checks


def main():
    global LOG_HANDLE
    start_time = time.time()
    timestamp = timestamp_now()
    script_dir = Path(__file__).resolve().parent
    output_root = Path(os.environ.get("EXPERIMENT_RESULT_ROOT", str(script_dir / "result")))
    output_dir = output_root / "experiment4_transient_mobility_rebound"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"experiment4_transient_mobility_rebound_{timestamp}"

    log_path = output_dir / f"{prefix}_run_log.txt"
    parameter_path = output_dir / f"{prefix}_parameters.txt"
    summary_path = output_dir / f"{prefix}_summary.txt"
    json_path = output_dir / f"{prefix}_results.json"
    trajectory_path = output_dir / f"{prefix}_trajectories.csv"
    scenario_path = output_dir / f"{prefix}_scenario_summary.csv"
    interval_path = output_dir / f"{prefix}_interval_identity.csv"
    checks_path = output_dir / f"{prefix}_automatic_checks.csv"
    figure_dir = output_dir / f"run_{timestamp}"
    figure_dir.mkdir(exist_ok=False)
    figure_stem = figure_dir / "experiment4_transient_mobility_rebound"

    LOG_HANDLE = open(log_path, "w", encoding="utf-8")
    active_font = configure_plot_font()

    try:
        log("=" * 88)
        log("Experiment 4: Transient Mobility Rebound and Its Critical Mechanism")
        log(f"Timestamp: {timestamp}")
        log(f"Output directory: {output_dir}")
        log(f"Python={platform.python_version()}, NumPy={np.__version__}")
        log(f"SciPy={__import__('scipy').__version__}, Matplotlib={matplotlib.__version__}")
        log(f"CPU count={os.cpu_count()}, parallel={ENABLE_CPU_PARALLEL}, workers={MAX_WORKERS}")
        log(f"Plot font requested={PLOT_FONT_REQUESTED}, active={active_font}")
        log("=" * 88)

        validate_parameters(BASE_PARAMS)
        log("[Stage 1/6] Solving the baseline endemic equilibrium...")
        baseline = solve_baseline_equilibrium(dict(BASE_PARAMS))
        log(f"  x*={baseline['x']}")
        log(f"  xbar*={baseline['z']}")
        log(f"  P*={baseline['P']}")
        log(f"  F*={baseline['F']}")
        log(f"  Theta*={baseline['theta']}")
        log(f"  pi*={baseline['y']}")
        log(f"  reduced residual={baseline['residual']:.3e}")
        log(f"  inner residual={baseline['inner_residual']:.3e}")
        log(f"  contraction L={contraction_constant(BASE_PARAMS):.12f}")

        scenarios = construct_scenarios(baseline)
        log("[Stage 2/6] Integrating the three full-ODE risk scenarios...")
        tasks = [(name, y0, dict(BASE_PARAMS)) for name, y0 in scenarios.items()]
        results = []
        if ENABLE_CPU_PARALLEL and MAX_WORKERS > 1:
            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                futures = {executor.submit(integrate_one_scenario, task): task[0] for task in tasks}
                for future in as_completed(futures):
                    results.append(future.result())
        else:
            results = [integrate_one_scenario(task) for task in tasks]
        results.sort(key=lambda r: ["A", "B", "C"].index(r["scenario"]))
        for r in results:
            m = r["metrics"]
            log(f"  Scenario {r['scenario']}: solver={m['solver_success']}, "
                f"risk_class={m['risk_classification_pass']}, event={m['mechanism_event_pass']}, "
                f"max FD error={m['max_finite_difference_error']:.3e}")

        log("[Stage 3/6] Building interval identities and automatic checks...")
        interval_rows = build_interval_rows(results)
        checks = automatic_checks(results, baseline, interval_rows)
        passed = sum(1 for c in checks if c["passed"])
        for c in checks:
            log(f"  {'PASS' if c['passed'] else 'FAIL'} | {c['check']} | {c['detail']}")
        log(f"  Automatic checks: {passed}/{len(checks)}")

        log("[Stage 4/6] Generating Figure 4...")
        make_figure4(results, active_font, figure_stem)

        log("[Stage 5/6] Saving trajectory data and reports...")
        trajectory_rows = [row for r in results for row in r["rows"]]
        scenario_rows = []
        for r in results:
            m = r["metrics"]
            row = {
                "scenario": m["scenario"],
                "description": m["description"],
                "risk_classification_pass": m["risk_classification_pass"],
                "mechanism_event_pass": m["mechanism_event_pass"],
                "x0_1": m["initial_conditions"]["x0"][0],
                "x0_2": m["initial_conditions"]["x0"][1],
                "P0_1": m["initial_conditions"]["P0"][0],
                "P0_2": m["initial_conditions"]["P0"][1],
                "F0_1": m["initial_conditions"]["F0"][0],
                "F0_2": m["initial_conditions"]["F0"][1],
                "Theta0_12": m["initial_conditions"]["Theta0"][0],
                "Theta0_21": m["initial_conditions"]["Theta0"][1],
                "dTheta0_12": m["initial_conditions"]["dTheta0"][0],
                "dTheta0_21": m["initial_conditions"]["dTheta0"][1],
                "dF0_1": m["initial_conditions"]["dF0"][0],
                "dF0_2": m["initial_conditions"]["dF0"][1],
                "pi0_12": m["pi_initial"][0],
                "pi0_21": m["pi_initial"][1],
                "piFinal_12": m["pi_final"][0],
                "piFinal_21": m["pi_final"][1],
                "piMax_12": m["pi_max"][0],
                "piMax_21": m["pi_max"][1],
                "max_abs_dTheta_12_first10": m["max_abs_dTheta_first_10_days"][0],
                "max_abs_dTheta_21_first10": m["max_abs_dTheta_first_10_days"][1],
                "max_FD_error": m["max_finite_difference_error"],
                "max_chain_identity_error": m["max_chain_identity_error"],
                "critical_threshold_mismatches": m["critical_threshold_mismatch_count"],
            }
            for key, ev in m["events"].items():
                row[f"{key}_exists"] = ev["exists"]
                row[f"{key}_start"] = ev["start"]
                row[f"{key}_end"] = ev["end"]
                row[f"{key}_duration"] = ev["duration"]
            scenario_rows.append(row)

        write_csv(trajectory_path, trajectory_rows)
        write_csv(scenario_path, scenario_rows)
        write_csv(interval_path, interval_rows)
        write_csv(checks_path, checks)

        parameter_record = {
            "experiment": "Experiment 4: Transient Mobility Rebound and Its Critical Mechanism",
            "timestamp": timestamp,
            "baseline_parameters": BASE_PARAMS,
            "baseline_equilibrium": {
                "x": baseline["x"], "xbar": baseline["z"], "P": baseline["P"],
                "F": baseline["F"], "Theta": baseline["theta"], "pi": baseline["y"],
                "reduced_residual": baseline["residual"],
                "inner_residual": baseline["inner_residual"],
                "contraction_L": contraction_constant(BASE_PARAMS),
            },
            "scenario_initial_conditions": {
                name: values for name, values in scenarios.items()
            },
            "time_interval": [T_START, T_END],
            "time_points": N_TIME_POINTS,
            "ODE_method": ODE_METHOD,
            "ODE_rtol": ODE_RTOL,
            "ODE_atol": ODE_ATOL,
            "ODE_max_step": ODE_MAX_STEP,
            "finite_difference_step": FINITE_DIFFERENCE_STEP,
            "classification_window": CLASSIFICATION_WINDOW,
            "risk_stable_tolerance": RISK_STABLE_TOL,
            "minimum_event_duration": MIN_EVENT_DURATION,
            "parallel_enabled": ENABLE_CPU_PARALLEL,
            "max_workers": MAX_WORKERS,
            "requested_plot_font": PLOT_FONT_REQUESTED,
            "active_plot_font": active_font,
        }
        with open(parameter_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(parameter_record), ensure_ascii=False, indent=2))

        summary_lines = [
            "Experiment 4 Summary: Transient Mobility Rebound and Its Critical Mechanism",
            "=" * 88,
            f"Timestamp: {timestamp}",
            "",
            "[Baseline equilibrium used to define initial conditions]",
            f"x* = {baseline['x'].tolist()}",
            f"xbar* = {baseline['z'].tolist()}",
            f"F* = {baseline['F'].tolist()}",
            f"Theta* = {baseline['theta'].tolist()}",
            f"pi* = {baseline['y'].tolist()}",
            f"Reduced equilibrium residual = {baseline['residual']:.6e}",
            f"Inner fixed-point residual = {baseline['inner_residual']:.6e}",
            f"Contraction constant L = {contraction_constant(BASE_PARAMS):.12f}",
            "",
            "[Three full-ODE scenarios]",
        ]
        for r in results:
            m = r["metrics"]
            summary_lines += [
                f"Scenario {m['scenario']}: {m['description']}",
                f"  x0={m['initial_conditions']['x0']}",
                f"  P0={m['initial_conditions']['P0']}",
                f"  F0={m['initial_conditions']['F0']}",
                f"  dTheta(0)={m['initial_conditions']['dTheta0']}",
                f"  dF(0)={m['initial_conditions']['dF0']}",
                f"  risk classification pass={m['risk_classification_pass']}",
                f"  mechanism event pass={m['mechanism_event_pass']}",
                f"  pi(0)={m['pi_initial']}; pi(80)={m['pi_final']}",
                f"  max dense-output FD error={m['max_finite_difference_error']:.6e}",
                f"  max chain identity error={m['max_chain_identity_error']:.6e}",
                f"  critical threshold mismatches={m['critical_threshold_mismatch_count']}",
            ]
            for key, ev in m["events"].items():
                if ev["exists"]:
                    summary_lines.append(
                        f"  {key}: [{ev['start']:.3f}, {ev['end']:.3f}], "
                        f"duration={ev['duration']:.3f}"
                    )
                else:
                    summary_lines.append(f"  {key}: no event")
            summary_lines.append("")

        summary_lines += [
            "[Automatic verification]",
            *[
                f"{'PASS' if c['passed'] else 'FAIL'} | {c['check']} | {c['detail']}"
                for c in checks
            ],
            "",
            f"Checks passed: {passed}/{len(checks)}",
            "",
            "[Interpretation boundaries]",
            "- A positive dot(pi_ij) at an instant does not mean mobility increases throughout the whole interval.",
            "- Scenario A is fatigue-driven rebound while perceived route risk is still increasing.",
            "- Scenario B is fatigue-driven rebound under approximately stable perceived route risk.",
            "- Scenario C is risk-relaxation-driven recovery while fatigue is declining; it is not classified as fatigue-driven rebound.",
            "- The three trajectories are representative parameter/initial-condition cases, not universal behavior for all initial states.",
            "- Mobility rebound is distinct from epidemic resurgence; epidemic consequences are reserved for Experiment 5.",
        ]
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines))

        results_json = {
            "experiment_name": parameter_record["experiment"],
            "timestamp": timestamp,
            "model_equations": {
                "state": "X=(x1,x2,P1,P2,F1,F2)",
                "risk_perception": "dP_i/dt=sigma_i*(xbar_i-P_i)",
                "mobility_reduction": "r_ij=eta_i*(1-F_i)*Theta_ij",
                "commuting_proportion": "pi_ij=q_i*(1-r_ij)",
                "fatigue": "dF_i/dt=alpha_i*r_ij-delta_i*F_i",
                "mobility_derivative": "dot(pi_ij)=q_i*eta_i*[Theta_ij*dot(F_i)-(1-F_i)*dot(Theta_ij)]",
                "critical_A": "A_i=alpha_i*eta_i*Theta_ij^2-dot(Theta_ij)",
                "critical_fatigue": "F_i^crit=A_i/(A_i+delta_i*Theta_ij), when A_i>0",
                "rebound_indicator": "B_i=(1-F_i)*A_i-delta_i*F_i*Theta_ij",
                "rebound_condition": "dot(pi_ij)>0 iff A_i>0 and F_i<F_i^crit",
            },
            "parameters": parameter_record,
            "scenario_metrics": [r["metrics"] for r in results],
            "interval_identity": interval_rows,
            "verification_checks": checks,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "matplotlib": matplotlib.__version__,
                "active_plot_font": active_font,
            },
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(results_json), f, ensure_ascii=False, indent=2)

        elapsed = time.time() - start_time
        log(f"[Stage 6/6] Finished in {elapsed:.2f} seconds.")
        log(f"Summary: {summary_path}")
        log(f"Results JSON: {json_path}")
        log(f"Figure: {figure_stem}.png/.pdf/.eps")
        log(f"Trajectory CSV: {trajectory_path}")
        log(f"Scenario CSV: {scenario_path}")
        log("=" * 88)

        if passed != len(checks):
            log("WARNING: One or more Experiment 4 checks failed. Do not accept the experiment yet.")
        else:
            log("All Experiment 4 automatic checks passed.")

    except Exception:
        log("FATAL ERROR:")
        log(traceback.format_exc())
        raise
    finally:
        if LOG_HANDLE is not None:
            LOG_HANDLE.close()
            LOG_HANDLE = None


if __name__ == "__main__":
    mp.freeze_support()
    main()
