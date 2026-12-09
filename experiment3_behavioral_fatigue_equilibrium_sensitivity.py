# -*- coding: utf-8 -*-
"""
实验3：行为疲劳的平衡效应、饱和效应与总敏感性
Experiment 3: Equilibrium Effects, Saturation, and Total Sensitivity of Behavioral Fatigue

目的：
1. 在固定路线风险下，验证疲劳积累率 alpha_i 与恢复率 delta_i 的直接比较静态效应；
2. 验证疲劳响应的饱和性质和边际效应递减；
3. 在完整耦合模型中，对 alpha_1, alpha_2, delta_1, delta_2 逐点重新求解地方病平衡；
4. 按论文 Appendix C.5 计算隐函数总导数，并用中心有限差分独立核验；
5. 统一使用居民感染率 x 与地理有效感染率 xbar，不混用。

运行：
    python experiment3_behavioral_fatigue_equilibrium_sensitivity.py

依赖：
    pip install numpy scipy matplotlib

设计说明：
- 本实验是 2-patch 小矩阵模型，2x2 矩阵采用稠密运算更直接，不需要稀疏矩阵。
- CPU 并行仅用于四个相互独立的参数延续扫描；每条参数延续内部保持顺序执行。
- 所有输出带时间戳，不覆盖历史结果。
"""

# =============================================================================
# 0. 导入程序包与全局设置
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
from scipy.optimize import least_squares

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ------------------------- 基准参数：与实验1、实验2保持一致 -------------------------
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

# ------------------------- CPU并行设置 -------------------------
ENABLE_CPU_PARALLEL = True
MAX_WORKERS = 4  # 四个独立参数扫描任务，不对单条延续链进行并行

# ------------------------- 数值求解设置 -------------------------
INNER_FP_TOL = 1.0e-13
INNER_FP_MAX_ITER = 20000
OUTER_RESIDUAL_TOL = 1.0e-10
ROOT_MAX_NFEV = 1200
POSITIVE_ROOT_MIN = 1.0e-9
FINITE_DIFFERENCE_REL_STEP = 2.0e-4
FD_ACCEPTANCE_TOL = 2.0e-4

# ------------------------- 参数扫描设置 -------------------------
# 固定风险直接效应扫描：宽区间，用于展示饱和趋势
DIRECT_ALPHA_GRID = np.geomspace(1.0e-3, 100.0, 721)
DIRECT_DELTA_GRID = np.geomspace(1.0e-3, 100.0, 721)

# 完整耦合扫描：围绕基准参数的0.25--4倍，逐点重新求解地方病平衡
COUPLED_SCAN_MULTIPLIERS = np.geomspace(0.25, 4.0, 25)

# 输出图形
PLOT_DPI = 600
PLOT_FONT_REQUESTED = "Times New Roman"

# 全局日志句柄（仅主进程写入）
LOG_HANDLE = None


def log(message):
    """同时写入控制台和主进程日志。"""
    global LOG_HANDLE
    line = str(message)
    print(line, flush=True)
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(line + "\n")
        LOG_HANDLE.flush()


def timestamp_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def configure_plot_font():
    """设置Times New Roman；若系统缺失则记录回退字体。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    if PLOT_FONT_REQUESTED in installed:
        active = PLOT_FONT_REQUESTED
    else:
        active = "DejaVu Serif"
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


def validate_parameters(p):
    """检查基准模型参数与扫描参数的基本可行性。"""
    if p["N1"] <= 0 or p["N2"] <= 0:
        raise ValueError("Patch populations must be positive.")
    for key in ("beta1", "beta2", "gamma1", "gamma2",
                "sigma1", "KP", "alpha1", "alpha2", "delta1",
                "delta2", "q1", "q2", "eta1", "eta2"):
        if p[key] <= 0:
            raise ValueError(f"{key} must be positive.")
    if p["sigma2"] <= 0:
        raise ValueError("sigma2 must be positive.")
    if not (0.0 < p["q1"] < 1.0 and 0.0 < p["q2"] < 1.0):
        raise ValueError("q1 and q2 must lie in (0,1).")
    if not (0.0 < p["eta1"] <= 1.0 and 0.0 < p["eta2"] <= 1.0):
        raise ValueError("eta1 and eta2 must lie in (0,1].")
    if not (0.0 <= p["omega"] <= 1.0):
        raise ValueError("omega must lie in [0,1].")


# =============================================================================
# 1. 统一模型函数：x为居民感染率，z=xbar为地理有效感染率
# =============================================================================
def phi(z, kp):
    return z / (kp + z)


def phi_prime(z, kp):
    return kp / (kp + z) ** 2


def effective_prevalence(a, b, x, p):
    """由居留时间矩阵计算两个地理区域内的有效感染率 xbar。"""
    x1, x2 = float(x[0]), float(x[1])
    n1, n2 = p["N1"], p["N2"]
    d1 = (1.0 - a) * n1 + b * n2
    d2 = a * n1 + (1.0 - b) * n2
    if d1 <= 0.0 or d2 <= 0.0:
        raise FloatingPointError("Geographical population denominator is non-positive.")
    z1 = ((1.0 - a) * n1 * x1 + b * n2 * x2) / d1
    z2 = (a * n1 * x1 + (1.0 - b) * n2 * x2) / d2
    return np.array([z1, z2], dtype=float), float(d1), float(d2)


def route_risk(z, p):
    """Theta=(Theta_12,Theta_21)，风险感知使用地理有效感染率z。"""
    z1, z2 = float(z[0]), float(z[1])
    w, kp = p["omega"], p["KP"]
    return np.array([
        w * phi(z1, kp) + (1.0 - w) * phi(z2, kp),
        (1.0 - w) * phi(z1, kp) + w * phi(z2, kp),
    ], dtype=float)


def mobility_response(theta, q, eta, delta, alpha):
    """平衡通勤比例映射 m_i(Theta_i)。"""
    denominator = delta + alpha * eta * theta
    return q * (1.0 - eta * delta * theta / denominator)


def mobility_response_prime(theta, q, eta, delta, alpha):
    """Appendix C.2: m_i'(Theta_i)。"""
    denominator = delta + alpha * eta * theta
    return -q * eta * delta ** 2 / denominator ** 2


def mobility_map(y, x, p):
    """内层固定点 T(y;x,p)，y=(a,b)。"""
    a, b = float(y[0]), float(y[1])
    z, _, _ = effective_prevalence(a, b, x, p)
    theta = route_risk(z, p)
    return np.array([
        mobility_response(theta[0], p["q1"], p["eta1"], p["delta1"], p["alpha1"]),
        mobility_response(theta[1], p["q2"], p["eta2"], p["delta2"], p["alpha2"]),
    ], dtype=float)


def solve_inner_fixed_point(x, p, tol=INNER_FP_TOL,
                            max_iter=INNER_FP_MAX_ITER):
    """Picard迭代求唯一内层移动固定点。"""
    y = np.array([0.75 * p["q1"], 0.75 * p["q2"]], dtype=float)
    for iteration in range(1, max_iter + 1):
        y_new = mobility_map(y, x, p)
        step = float(np.linalg.norm(y_new - y, ord=np.inf))
        y = y_new
        if step <= tol:
            residual = float(np.linalg.norm(mobility_map(y, x, p) - y, ord=np.inf))
            return y, iteration, residual, residual <= 10.0 * tol
    residual = float(np.linalg.norm(mobility_map(y, x, p) - y, ord=np.inf))
    return y, max_iter, residual, False


def infection_matrix(y, p):
    """L(y)使lambda=L(y)z；beta_j对应地理区域j的传播率。"""
    a, b = float(y[0]), float(y[1])
    return np.array([
        [(1.0 - a) * p["beta1"], a * p["beta2"]],
        [b * p["beta1"], (1.0 - b) * p["beta2"]],
    ], dtype=float)


def infection_pressure(x, y, p):
    z, _, _ = effective_prevalence(y[0], y[1], x, p)
    lam = infection_matrix(y, p) @ z
    return lam, z


def reduced_equilibrium(x, p, return_aux=False):
    """H_i(x)=gamma_i*x_i-(1-x_i)*lambda_i(x)。"""
    y, iters, fp_res, fp_ok = solve_inner_fixed_point(x, p)
    lam, z = infection_pressure(x, y, p)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    H = gamma * np.asarray(x, dtype=float) - (1.0 - np.asarray(x, dtype=float)) * lam
    if return_aux:
        return H, {
            "y": y, "lambda": lam, "z": z,
            "inner_iterations": iters,
            "inner_residual": fp_res,
            "inner_converged": fp_ok,
        }
    return H


def solve_endemic_equilibrium(p, x_initial=None):
    """有界最小二乘求解正地方病平衡点，并严格检查残差。"""
    validate_parameters(p)
    if x_initial is None:
        x_initial = np.array([0.60, 0.55], dtype=float)
    x_initial = np.clip(np.asarray(x_initial, dtype=float), 1.0e-7, 1.0 - 1.0e-7)

    def fun(x):
        return reduced_equilibrium(x, p)

    result = least_squares(
        fun, x_initial,
        bounds=(np.array([1.0e-10, 1.0e-10]),
                np.array([1.0 - 1.0e-10, 1.0 - 1.0e-10])),
        xtol=1.0e-13, ftol=1.0e-13, gtol=1.0e-13,
        max_nfev=ROOT_MAX_NFEV,
        x_scale="jac",
    )
    x = np.asarray(result.x, dtype=float)
    H, aux = reduced_equilibrium(x, p, return_aux=True)
    residual = float(np.linalg.norm(H, ord=np.inf))

    if (not result.success) or residual > OUTER_RESIDUAL_TOL:
        # 独立初值回退，避免把某个局部求解失败误判为无平衡点。
        seeds = [
            np.array([0.65, 0.60]),
            np.array([0.45, 0.40]),
            np.array([0.80, 0.75]),
            np.array([0.30, 0.25]),
        ]
        best = (residual, x, aux, result)
        for seed in seeds:
            rr = least_squares(
                fun, np.clip(seed, 1.0e-7, 1.0 - 1.0e-7),
                bounds=(np.array([1.0e-10, 1.0e-10]),
                        np.array([1.0 - 1.0e-10, 1.0 - 1.0e-10])),
                xtol=1.0e-13, ftol=1.0e-13, gtol=1.0e-13,
                max_nfev=ROOT_MAX_NFEV, x_scale="jac",
            )
            xx = np.asarray(rr.x, dtype=float)
            hh, aa = reduced_equilibrium(xx, p, return_aux=True)
            res = float(np.linalg.norm(hh, ord=np.inf))
            if res < best[0]:
                best = (res, xx, aa, rr)
        residual, x, aux, result = best

    if residual > OUTER_RESIDUAL_TOL:
        raise RuntimeError(
            f"Endemic equilibrium solver failed: residual={residual:.3e}, "
            f"status={result.message}"
        )
    if np.min(x) <= POSITIVE_ROOT_MIN or np.max(x) >= 1.0:
        raise RuntimeError(f"Computed equilibrium is not strictly positive: {x}")

    return build_equilibrium(p, x, aux, residual, bool(result.success))


def build_equilibrium(p, x, aux=None, residual=None, solver_success=True):
    """由x*重构y*, xbar*, P*, F*, r*, pi*和完整六维ODE残差。"""
    if aux is None:
        H, aux = reduced_equilibrium(x, p, return_aux=True)
        residual = float(np.linalg.norm(H, ord=np.inf))
    y = np.asarray(aux["y"], dtype=float)
    z, _, _ = effective_prevalence(y[0], y[1], x, p)
    theta = route_risk(z, p)

    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    sigma = np.array([p["sigma1"], p["sigma2"]], dtype=float)

    D = delta + alpha * eta * theta
    F = alpha * eta * theta / D
    r = eta * delta * theta / D
    pi = q * (1.0 - r)
    lam = infection_matrix(y, p) @ z

    # 完整状态顺序 X=(x1,x2,P1,P2,F1,F2)，且 P*=xbar*=z。
    ode = np.concatenate([
        (1.0 - x) * lam - gamma * x,
        sigma * (z - z),
        alpha * r - delta * F,
    ])
    mobility_mismatch = float(np.linalg.norm(y - pi, ord=np.inf))
    full_residual = float(np.linalg.norm(ode, ord=np.inf))

    return {
        "x": np.asarray(x, dtype=float),
        "y": y,
        "z": z,
        "P": z.copy(),
        "theta": theta,
        "F": F,
        "r": r,
        "pi": pi,
        "lambda": lam,
        "chi": alpha * eta * theta / delta,
        "reduced_residual": float(residual),
        "full_ode_residual": full_residual,
        "mobility_mismatch": mobility_mismatch,
        "inner_residual": float(aux["inner_residual"]),
        "inner_iterations": int(aux["inner_iterations"]),
        "inner_converged": bool(aux["inner_converged"]),
        "solver_success": bool(solver_success),
    }


def contraction_constant(p):
    """严格沿用实验2 Appendix C.2 的移动比例下界与收缩常数。"""
    theta_max = 1.0 / (p["KP"] + 1.0)
    a_lower = mobility_response(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_lower = mobility_response(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    n1, n2 = p["N1"], p["N2"]
    q1, q2 = p["q1"], p["q2"]
    c1 = n2 * (q2 + 1.0 - a_lower) / (n1 * (1.0 - q1) ** 2)
    c2 = n1 * (1.0 - b_lower + q1) / (n2 * (1.0 - q2) ** 2)
    l1 = p["q1"] * p["eta1"] / p["KP"] * (
        p["omega"] * c1 + (1.0 - p["omega"]) * c2
    )
    l2 = p["q2"] * p["eta2"] / p["KP"] * (
        (1.0 - p["omega"]) * c1 + p["omega"] * c2
    )
    return max(l1, l2)


# =============================================================================
# 2. 固定风险下的直接比较静态效应与饱和效应
# =============================================================================
def fixed_risk_metrics(alpha, delta, eta, theta, q):
    D = delta + alpha * eta * theta
    F = alpha * eta * theta / D
    r = eta * delta * theta / D
    pi = q * (1.0 - r)
    chi = alpha * eta * theta / delta
    return F, r, pi, chi, D


def direct_alpha_rows(theta_base):
    rows = []
    for i in range(2):
        patch = i + 1
        alpha0 = BASE_PARAMS[f"alpha{i+1}"]
        delta = BASE_PARAMS[f"delta{i+1}"]
        eta = BASE_PARAMS[f"eta{i+1}"]
        q = BASE_PARAMS[f"q{i+1}"]
        theta = float(theta_base[i])
        for alpha in DIRECT_ALPHA_GRID:
            F, r, pi, chi, D = fixed_risk_metrics(alpha, delta, eta, theta, q)
            dF = eta * delta * theta / D**2
            dr = -eta**2 * delta * theta**2 / D**2
            dpi = q * eta**2 * delta * theta**2 / D**2
            d2F = -2.0 * eta**2 * delta * theta**2 / D**3
            d2pi = -2.0 * q * eta**3 * delta * theta**3 / D**3
            rows.append({
                "patch": patch, "parameter": f"alpha{patch}",
                "alpha": float(alpha), "delta_fixed": delta,
                "Theta_fixed": theta, "F_star": F, "r_star": r,
                "pi_star": pi, "chi_star": chi,
                "dF_dalpha_fixed_risk": dF,
                "dr_dalpha_fixed_risk": dr,
                "dpi_dalpha_fixed_risk": dpi,
                "d2F_dalpha2_fixed_risk": d2F,
                "d2pi_dalpha2_fixed_risk": d2pi,
            })
    return rows


def direct_delta_rows(theta_base):
    rows = []
    for i in range(2):
        patch = i + 1
        alpha = BASE_PARAMS[f"alpha{i+1}"]
        delta0 = BASE_PARAMS[f"delta{i+1}"]
        eta = BASE_PARAMS[f"eta{i+1}"]
        q = BASE_PARAMS[f"q{i+1}"]
        theta = float(theta_base[i])
        for delta in DIRECT_DELTA_GRID:
            F, r, pi, chi, D = fixed_risk_metrics(alpha, delta, eta, theta, q)
            dF = -alpha * eta * theta / D**2
            dr = alpha * eta**2 * theta**2 / D**2
            dpi = -q * alpha * eta**2 * theta**2 / D**2
            d2F = 2.0 * alpha * eta * theta / D**3
            d2pi = 2.0 * q * alpha * eta**2 * theta**2 / D**3
            rows.append({
                "patch": patch, "parameter": f"delta{patch}",
                "alpha_fixed": alpha, "delta": float(delta),
                "Theta_fixed": theta, "F_star": F, "r_star": r,
                "pi_star": pi, "chi_star": chi,
                "dF_ddelta_fixed_risk": dF,
                "dr_ddelta_fixed_risk": dr,
                "dpi_ddelta_fixed_risk": dpi,
                "d2F_ddelta2_fixed_risk": d2F,
                "d2pi_ddelta2_fixed_risk": d2pi,
            })
    return rows


# =============================================================================
# 3. Appendix C.1--C.5：完整耦合系统隐函数总导数
# =============================================================================
def sensitivity_matrices(p, eq):
    """构造X_x, X_y, W, M', T_x, T_y, Hhat_x, Hhat_y和J_H。"""
    x = eq["x"]
    a, b = eq["y"]
    z = eq["z"]
    theta = eq["theta"]
    lam = eq["lambda"]

    n1, n2 = p["N1"], p["N2"]
    d1 = (1.0 - a) * n1 + b * n2
    d2 = a * n1 + (1.0 - b) * n2

    # Appendix C.1, Eq. (161)--(162)
    X_x = np.array([
        [(1.0 - a) * n1 / d1, b * n2 / d1],
        [a * n1 / d2, (1.0 - b) * n2 / d2],
    ], dtype=float)

    X_y = np.array([
        [
            n1 * n2 * b * (x[1] - x[0]) / d1**2,
            n1 * n2 * (1.0 - a) * (x[1] - x[0]) / d1**2,
        ],
        [
            n1 * n2 * (1.0 - b) * (x[0] - x[1]) / d2**2,
            n1 * n2 * a * (x[0] - x[1]) / d2**2,
        ],
    ], dtype=float)

    # Appendix C.2, Eq. (165): W = D_Theta / D_z
    W = np.array([
        [p["omega"] * phi_prime(z[0], p["KP"]),
         (1.0 - p["omega"]) * phi_prime(z[1], p["KP"])],
        [(1.0 - p["omega"]) * phi_prime(z[0], p["KP"]),
         p["omega"] * phi_prime(z[1], p["KP"])],
    ], dtype=float)

    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    D = delta + alpha * eta * theta
    mprime = -q * eta * delta**2 / D**2
    Mprime = np.diag(mprime)

    T_x = Mprime @ W @ X_x
    T_y = Mprime @ W @ X_y

    # Appendix C.4--C.5, Eq. (169), (175)--(177)
    Lmat = infection_matrix(eq["y"], p)
    C_y = np.diag([
        p["beta2"] * z[1] - p["beta1"] * z[0],
        p["beta1"] * z[0] - p["beta2"] * z[1],
    ])
    D_one_minus_x = np.diag(1.0 - x)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)

    Hhat_x = np.diag(gamma + lam) - D_one_minus_x @ Lmat @ X_x
    Hhat_y = -D_one_minus_x @ (Lmat @ X_y + C_y)

    I2 = np.eye(2)
    inv_inner = np.linalg.solve(I2 - T_y, I2)
    J_H = Hhat_x + Hhat_y @ inv_inner @ T_x

    return {
        "X_x": X_x, "X_y": X_y, "W": W, "Mprime": Mprime,
        "T_x": T_x, "T_y": T_y,
        "Hhat_x": Hhat_x, "Hhat_y": Hhat_y,
        "J_H": J_H, "inv_inner": inv_inner,
        "Lmat": Lmat, "C_y": C_y,
    }


def total_sensitivity(p, eq, parameter_name):
    """Appendix C.5: 对alpha1,alpha2,delta1,delta2计算完整隐函数总导数。"""
    mats = sensitivity_matrices(p, eq)
    x, y, z = eq["x"], eq["y"], eq["z"]
    theta = eq["theta"]

    alpha = np.array([p["alpha1"], p["alpha2"]], dtype=float)
    delta = np.array([p["delta1"], p["delta2"]], dtype=float)
    eta = np.array([p["eta1"], p["eta2"]], dtype=float)
    q = np.array([p["q1"], p["q2"]], dtype=float)
    D = delta + alpha * eta * theta

    # Eq. (178)--(179): direct derivative T_theta at fixed x,y.
    T_theta = np.zeros(2, dtype=float)
    if parameter_name.startswith("alpha"):
        k = int(parameter_name[-1]) - 1
        T_theta[k] = q[k] * eta[k]**2 * delta[k] * theta[k]**2 / D[k]**2
    elif parameter_name.startswith("delta"):
        k = int(parameter_name[-1]) - 1
        T_theta[k] = -q[k] * alpha[k] * eta[k]**2 * theta[k]**2 / D[k]**2
    else:
        raise ValueError(f"Unsupported sensitivity parameter: {parameter_name}")

    # Eq. (181): dx*/dtheta
    rhs = mats["Hhat_y"] @ mats["inv_inner"] @ T_theta
    dx = -np.linalg.solve(mats["J_H"], rhs)

    # Eq. (182): dy*/dtheta
    dy = mats["inv_inner"] @ (mats["T_x"] @ dx + T_theta)

    # Eq. (183)--(184): dz*/dtheta and dTheta*/dtheta
    dz = mats["X_x"] @ dx + mats["X_y"] @ dy
    dtheta = mats["W"] @ dz

    # Eq. (185)--(187): total derivatives of r*, F*, pi*
    dr = eta * delta**2 / D**2 * dtheta
    dF = alpha * eta * delta / D**2 * dtheta
    k = int(parameter_name[-1]) - 1
    if parameter_name.startswith("alpha"):
        dr[k] -= eta[k]**2 * delta[k] * theta[k]**2 / D[k]**2
        dF[k] += eta[k] * delta[k] * theta[k] / D[k]**2
    else:
        dr[k] += alpha[k] * eta[k]**2 * theta[k]**2 / D[k]**2
        dF[k] -= alpha[k] * eta[k] * theta[k] / D[k]**2
    dpi = -q * dr

    det_jh = float(np.linalg.det(mats["J_H"]))
    cond_inner = float(np.linalg.cond(np.eye(2) - mats["T_y"]))

    if abs(det_jh) < 1.0e-12:
        raise np.linalg.LinAlgError(f"J_H is nearly singular: det={det_jh:.3e}")

    return {
        "dx": dx, "dy": dy, "dz": dz, "dtheta": dtheta,
        "dr": dr, "dF": dF, "dpi": dpi,
        "det_J_H": det_jh,
        "condition_I_minus_Ty": cond_inner,
        "T_theta": T_theta,
        "J_H": mats["J_H"],
    }


# =============================================================================
# 4. 完整耦合参数扫描：四个独立任务并行，每条延续链顺序计算
# =============================================================================
def parameter_sweep_worker(parameter_name, values, baseline_params):
    """子进程执行一个疲劳参数的完整耦合延续扫描。"""
    p0 = dict(baseline_params)
    baseline_eq = solve_endemic_equilibrium(p0)
    x_seed = baseline_eq["x"].copy()
    records = []

    for idx, value in enumerate(values):
        p = dict(p0)
        p[parameter_name] = float(value)
        eq = solve_endemic_equilibrium(p, x_initial=x_seed)
        x_seed = eq["x"].copy()

        sens = total_sensitivity(p, eq, parameter_name)
        row = {
            "parameter": parameter_name,
            "parameter_value": float(value),
            "x1_star": float(eq["x"][0]),
            "x2_star": float(eq["x"][1]),
            "xbar1_star": float(eq["z"][0]),
            "xbar2_star": float(eq["z"][1]),
            "P1_star": float(eq["P"][0]),
            "P2_star": float(eq["P"][1]),
            "Theta12_star": float(eq["theta"][0]),
            "Theta21_star": float(eq["theta"][1]),
            "a_pi12_star": float(eq["y"][0]),
            "b_pi21_star": float(eq["y"][1]),
            "F1_star": float(eq["F"][0]),
            "F2_star": float(eq["F"][1]),
            "r12_star": float(eq["r"][0]),
            "r21_star": float(eq["r"][1]),
            "pi12_star": float(eq["pi"][0]),
            "pi21_star": float(eq["pi"][1]),
            "chi1_star": float(eq["chi"][0]),
            "chi2_star": float(eq["chi"][1]),
            "d_x1_dtheta": float(sens["dx"][0]),
            "d_x2_dtheta": float(sens["dx"][1]),
            "d_a_dtheta": float(sens["dy"][0]),
            "d_b_dtheta": float(sens["dy"][1]),
            "d_xbar1_dtheta": float(sens["dz"][0]),
            "d_xbar2_dtheta": float(sens["dz"][1]),
            "d_Theta12_dtheta": float(sens["dtheta"][0]),
            "d_Theta21_dtheta": float(sens["dtheta"][1]),
            "d_r12_dtheta": float(sens["dr"][0]),
            "d_r21_dtheta": float(sens["dr"][1]),
            "d_F1_dtheta": float(sens["dF"][0]),
            "d_F2_dtheta": float(sens["dF"][1]),
            "d_pi12_dtheta": float(sens["dpi"][0]),
            "d_pi21_dtheta": float(sens["dpi"][1]),
            "det_J_H": float(sens["det_J_H"]),
            "cond_I_minus_Ty": float(sens["condition_I_minus_Ty"]),
            "contraction_L": float(contraction_constant(p)),
            "reduced_residual": float(eq["reduced_residual"]),
            "full_ode_residual": float(eq["full_ode_residual"]),
            "inner_residual": float(eq["inner_residual"]),
            "mobility_mismatch": float(eq["mobility_mismatch"]),
            "inner_iterations": int(eq["inner_iterations"]),
            "inner_converged": bool(eq["inner_converged"]),
            "solver_success": bool(eq["solver_success"]),
            "scan_index": int(idx),
        }
        records.append(row)

    return parameter_name, records


def run_coupled_scans():
    parameter_names = ["alpha1", "alpha2", "delta1", "delta2"]
    tasks = []
    for name in parameter_names:
        base = BASE_PARAMS[name]
        values = (base * COUPLED_SCAN_MULTIPLIERS).astype(float).tolist()
        tasks.append((name, values, dict(BASE_PARAMS)))

    results = {}
    if ENABLE_CPU_PARALLEL and len(tasks) > 1:
        workers = min(MAX_WORKERS, len(tasks), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(parameter_sweep_worker, *task): task[0]
                for task in tasks
            }
            for future in as_completed(futures):
                name, records = future.result()
                results[name] = records
    else:
        for task in tasks:
            name, records = parameter_sweep_worker(*task)
            results[name] = records

    # 统一按参数和扫描索引排序，确保输出可复现。
    all_rows = []
    for name in parameter_names:
        all_rows.extend(sorted(results[name], key=lambda r: r["scan_index"]))
    return all_rows


# =============================================================================
# 5. 中心有限差分独立核验 Appendix C.5 的总导数
# =============================================================================
def observables_vector(eq):
    return {
        "x": eq["x"].copy(),
        "y": eq["y"].copy(),
        "z": eq["z"].copy(),
        "theta": eq["theta"].copy(),
        "r": eq["r"].copy(),
        "F": eq["F"].copy(),
        "pi": eq["pi"].copy(),
    }


def finite_difference_validation(coupled_rows):
    """对四个疲劳参数分别取低、中、高三个点，验证所有总导数。"""
    selected = []
    for name in ("alpha1", "alpha2", "delta1", "delta2"):
        rows = [r for r in coupled_rows if r["parameter"] == name]
        for index in (0, len(rows) // 2, len(rows) - 1):
            selected.append(rows[index])

    fd_rows = []
    vector_keys = {
        "x": ("d_x1_dtheta", "d_x2_dtheta"),
        "y": ("d_a_dtheta", "d_b_dtheta"),
        "z": ("d_xbar1_dtheta", "d_xbar2_dtheta"),
        "theta": ("d_Theta12_dtheta", "d_Theta21_dtheta"),
        "r": ("d_r12_dtheta", "d_r21_dtheta"),
        "F": ("d_F1_dtheta", "d_F2_dtheta"),
        "pi": ("d_pi12_dtheta", "d_pi21_dtheta"),
    }

    for row in selected:
        name = row["parameter"]
        value = row["parameter_value"]
        p = dict(BASE_PARAMS)
        p[name] = value
        x0 = np.array([row["x1_star"], row["x2_star"]], dtype=float)
        eq0 = solve_endemic_equilibrium(p, x_initial=x0)
        sens = total_sensitivity(p, eq0, name)

        h = max(1.0e-8, FINITE_DIFFERENCE_REL_STEP * abs(value))
        p_plus = dict(p)
        p_minus = dict(p)
        p_plus[name] = value + h
        p_minus[name] = value - h
        eq_plus = solve_endemic_equilibrium(p_plus, x_initial=x0)
        eq_minus = solve_endemic_equilibrium(p_minus, x_initial=x0)
        obs_plus = observables_vector(eq_plus)
        obs_minus = observables_vector(eq_minus)
        fd = {
            key: (obs_plus[key] - obs_minus[key]) / (2.0 * h)
            for key in vector_keys
        }
        analytic = {
            "x": sens["dx"], "y": sens["dy"], "z": sens["dz"],
            "theta": sens["dtheta"], "r": sens["dr"],
            "F": sens["dF"], "pi": sens["dpi"],
        }

        row_out = {
            "parameter": name,
            "parameter_value": value,
            "finite_difference_step": h,
            "det_J_H": sens["det_J_H"],
            "condition_I_minus_Ty": sens["condition_I_minus_Ty"],
        }
        all_errors = []
        for key, colnames in vector_keys.items():
            err = np.abs(analytic[key] - fd[key])
            row_out[f"{key}_analytic_1"] = float(analytic[key][0])
            row_out[f"{key}_analytic_2"] = float(analytic[key][1])
            row_out[f"{key}_finite_difference_1"] = float(fd[key][0])
            row_out[f"{key}_finite_difference_2"] = float(fd[key][1])
            row_out[f"{key}_max_abs_error"] = float(np.max(err))
            all_errors.extend(err.tolist())
        row_out["maximum_absolute_error_all_derivatives"] = float(max(all_errors))
        row_out["passed"] = bool(row_out["maximum_absolute_error_all_derivatives"]
                                 <= FD_ACCEPTANCE_TOL)
        fd_rows.append(row_out)

    return fd_rows


# =============================================================================
# 6. CSV、JSON、TXT输出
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
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# =============================================================================
# 7. Figure 3：四面板综合图
# =============================================================================
def make_figure3(alpha_rows, delta_rows, coupled_rows, fd_rows,
                 baseline_eq, active_font, output_stem):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.27))
    axA, axB, axC, axD = axes.ravel()

    # Panel A：固定风险下alpha的直接效应
    alpha_rows = sorted(alpha_rows, key=lambda r: (r["patch"], r["alpha"]))
    for patch in (1, 2):
        rows = [r for r in alpha_rows if r["patch"] == patch]
        xx = np.array([r["alpha"] for r in rows])
        axA.plot(xx, [r["F_star"] for r in rows],
                 label=fr"$F_{patch}^*$", linewidth=1.8)
        axA.plot(xx, [r["r_star"] for r in rows],
                 label=fr"$r_{patch}^*$", linewidth=1.5, linestyle="--")
        axA.plot(xx, [r["pi_star"] for r in rows],
                 label=fr"$\pi_{patch}^*$", linewidth=1.5, linestyle=":")
    axA.set_xscale("log")
    axA.set_ylim(-0.03, 1.03)
    axA.set_xlabel(r"Fatigue accumulation rate $\alpha_i$")
    axA.set_ylabel("Equilibrium level")
    axA.set_title("(A) Direct effects of fatigue accumulation")
    axA.grid(True, alpha=0.25)
    axA.legend(ncol=3, frameon=False, loc="best")

    # Panel B：固定风险下delta的直接效应
    delta_rows = sorted(delta_rows, key=lambda r: (r["patch"], r["delta"]))
    for patch in (1, 2):
        rows = [r for r in delta_rows if r["patch"] == patch]
        xx = np.array([r["delta"] for r in rows])
        axB.plot(xx, [r["F_star"] for r in rows],
                 label=fr"$F_{patch}^*$", linewidth=1.8)
        axB.plot(xx, [r["r_star"] for r in rows],
                 label=fr"$r_{patch}^*$", linewidth=1.5, linestyle="--")
        axB.plot(xx, [r["pi_star"] for r in rows],
                 label=fr"$\pi_{patch}^*$", linewidth=1.5, linestyle=":")
    axB.set_xscale("log")
    axB.set_ylim(-0.03, 1.03)
    axB.set_xlabel(r"Fatigue recovery rate $\delta_i$")
    axB.set_ylabel("Equilibrium level")
    axB.set_title("(B) Direct effects of fatigue recovery")
    axB.grid(True, alpha=0.25)
    axB.legend(ncol=3, frameon=False, loc="best")

    # Panel C：基准参数处完整耦合总敏感性，区分两个通勤方向
    names = ["alpha1", "alpha2", "delta1", "delta2"]
    labels = [r"$\alpha_1$", r"$\alpha_2$", r"$\delta_1$", r"$\delta_2$"]
    base_rows = {}
    for name in names:
        candidates = [r for r in coupled_rows if r["parameter"] == name]
        base_value = BASE_PARAMS[name]
        base_rows[name] = min(candidates,
                              key=lambda r: abs(r["parameter_value"] - base_value))
    vals12 = [base_rows[n]["d_pi12_dtheta"] for n in names]
    vals21 = [base_rows[n]["d_pi21_dtheta"] for n in names]
    xpos = np.arange(len(names))
    width = 0.36
    axC.bar(xpos - width / 2, vals12, width, label=r"$d\pi_{12}^*/d\vartheta$")
    axC.bar(xpos + width / 2, vals21, width, label=r"$d\pi_{21}^*/d\vartheta$")
    axC.axhline(0.0, color="black", linewidth=0.8)
    axC.set_xticks(xpos, labels)
    axC.set_ylabel("Total equilibrium sensitivity")
    axC.set_title("(C) Fully coupled total sensitivity at baseline")
    axC.grid(True, axis="y", alpha=0.25)
    axC.legend(frameon=False, loc="best")

    # Panel D：解析总导数与中心有限差分的独立比较（通勤比例）
    for name in names:
        for flow in (1, 2):
            x_analytic = [r[f"pi_analytic_{flow}"] for r in fd_rows
                          if r["parameter"] == name]
            y_fd = [r[f"pi_finite_difference_{flow}"] for r in fd_rows
                    if r["parameter"] == name]
            if x_analytic:
                axD.scatter(x_analytic, y_fd, s=24, alpha=0.8,
                            label=f"{name}, flow {flow}")
    all_vals = []
    for r in fd_rows:
        for k in (1, 2):
            all_vals.extend([r[f"pi_analytic_{k}"],
                             r[f"pi_finite_difference_{k}"]])
    vmax = max(1.0e-8, max(abs(v) for v in all_vals))
    lim = 1.12 * vmax
    axD.plot([-lim, lim], [-lim, lim], "k--", linewidth=1.0,
             label="45-degree reference")
    axD.set_xlim(-lim, lim)
    axD.set_ylim(-lim, lim)
    axD.set_xlabel("Implicit-function derivative")
    axD.set_ylabel("Central finite-difference derivative")
    axD.set_title("(D) Analytical versus finite-difference sensitivity")
    axD.grid(True, alpha=0.25)
    axD.legend(frameon=False, fontsize=6, ncol=2, loc="best")

    fig.suptitle(
        "Equilibrium Effects and Sensitivity of Behavioral Fatigue",
        fontsize=13, y=0.995
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf", "eps"):
        path = output_stem.with_suffix(f".{ext}")
        if ext == "png":
            fig.savefig(path, dpi=PLOT_DPI, transparent=True)
        else:
            fig.savefig(path, transparent=True)
    plt.close(fig)


# =============================================================================
# 8. 自动验收
# =============================================================================
def monotonic_check(rows, patch, variable, direction):
    rr = sorted([r for r in rows if r["patch"] == patch],
                key=lambda r: r[variable])
    F = np.array([r["F_star"] for r in rr])
    red = np.array([r["r_star"] for r in rr])
    pi = np.array([r["pi_star"] for r in rr])
    tol = 1.0e-10
    if direction == "alpha":
        return (np.all(np.diff(F) >= -tol)
                and np.all(np.diff(red) <= tol)
                and np.all(np.diff(pi) >= -tol))
    return (np.all(np.diff(F) <= tol)
            and np.all(np.diff(red) >= -tol)
            and np.all(np.diff(pi) <= tol))


def run_checks(alpha_rows, delta_rows, coupled_rows, fd_rows,
               baseline_eq, direct_theta):
    checks = []
    def add(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add("Baseline endemic equilibrium residual", 
        baseline_eq["reduced_residual"] <= OUTER_RESIDUAL_TOL
        and baseline_eq["full_ode_residual"] <= OUTER_RESIDUAL_TOL,
        f"reduced={baseline_eq['reduced_residual']:.3e}, full={baseline_eq['full_ode_residual']:.3e}")
    add("Baseline inner mobility fixed point converged",
        baseline_eq["inner_converged"] and baseline_eq["inner_residual"] <= 1.0e-11,
        f"residual={baseline_eq['inner_residual']:.3e}")
    add("Uniform inner contraction condition L<1",
        contraction_constant(BASE_PARAMS) < 1.0,
        f"L={contraction_constant(BASE_PARAMS):.12f}")

    direct_alpha_ok = all(monotonic_check(alpha_rows, i, "alpha", "alpha")
                          for i in (1, 2))
    direct_delta_ok = all(monotonic_check(delta_rows, i, "delta", "delta")
                          for i in (1, 2))
    add("Fixed-risk alpha monotonicity: F up, r down, pi up", direct_alpha_ok)
    add("Fixed-risk delta monotonicity: F down, r up, pi down", direct_delta_ok)

    curvature_alpha = all(
        all(r["d2F_dalpha2_fixed_risk"] <= 1.0e-12
            and r["d2pi_dalpha2_fixed_risk"] <= 1.0e-12
            for r in alpha_rows if r["patch"] == i)
        for i in (1, 2)
    )
    curvature_delta = all(
        all(r["d2F_ddelta2_fixed_risk"] >= -1.0e-12
            and r["d2pi_ddelta2_fixed_risk"] >= -1.0e-12
            for r in delta_rows if r["patch"] == i)
        for i in (1, 2)
    )
    add("Fixed-risk alpha second-derivative signs", curvature_alpha)
    add("Fixed-risk delta second-derivative signs", curvature_delta)

    alpha_max_ok = True
    delta_max_ok = True
    for i in (1, 2):
        ar = max([r for r in alpha_rows if r["patch"] == i],
                 key=lambda r: r["alpha"])
        dr = max([r for r in delta_rows if r["patch"] == i],
                 key=lambda r: r["delta"])
        alpha_max_ok &= (abs(ar["F_star"] - 1.0) < 0.01
                         and abs(ar["pi_star"] - BASE_PARAMS[f"q{i}"]) < 0.01)
        expected_r = BASE_PARAMS[f"eta{i}"] * direct_theta[i-1]
        expected_pi = BASE_PARAMS[f"q{i}"] * (1.0 - expected_r)
        delta_max_ok &= (dr["F_star"] < 0.01
                         and abs(dr["r_star"] - expected_r) < 0.01
                         and abs(dr["pi_star"] - expected_pi) < 0.01)
    add("Alpha saturation limits", alpha_max_ok)
    add("Delta saturation limits", delta_max_ok)

    all_scan_roots = all(
        r["reduced_residual"] <= OUTER_RESIDUAL_TOL
        and r["full_ode_residual"] <= OUTER_RESIDUAL_TOL
        and r["inner_converged"]
        and r["mobility_mismatch"] <= 1.0e-10
        and 0.0 < r["x1_star"] < 1.0
        and 0.0 < r["x2_star"] < 1.0
        and 0.0 <= r["F1_star"] < 1.0
        and 0.0 <= r["F2_star"] < 1.0
        and 0.0 <= r["xbar1_star"] <= 1.0
        and 0.0 <= r["xbar2_star"] <= 1.0
        and 0.0 <= r["pi12_star"] <= BASE_PARAMS["q1"]
        and 0.0 <= r["pi21_star"] <= BASE_PARAMS["q2"]
        for r in coupled_rows
    )
    add("All coupled parameter scans have feasible equilibria and small residuals",
        all_scan_roots,
        f"scan points={len(coupled_rows)}")

    all_scan_contraction = all(r["contraction_L"] < 1.0 for r in coupled_rows)
    add("Inner mobility contraction condition L<1 throughout all parameter scans",
        all_scan_contraction,
        f"L range=[{min(r['contraction_L'] for r in coupled_rows):.6f}, "
        f"{max(r['contraction_L'] for r in coupled_rows):.6f}]")

    all_jacobian_ok = all(
        np.isfinite(r["det_J_H"]) and abs(r["det_J_H"]) > 1.0e-12
        and np.isfinite(r["cond_I_minus_Ty"])
        for r in coupled_rows
    )
    add("All implicit-function Jacobians are nonsingular", all_jacobian_ok)

    fd_max = max(r["maximum_absolute_error_all_derivatives"] for r in fd_rows)
    fd_ok = all(r["passed"] for r in fd_rows)
    add("Appendix C.5 total derivatives agree with central finite differences",
        fd_ok, f"max absolute error={fd_max:.3e}, tolerance={FD_ACCEPTANCE_TOL:.1e}")

    return checks, fd_max


# =============================================================================
# 9. 主程序
# =============================================================================
def main():
    global LOG_HANDLE
    start = time.time()
    timestamp = timestamp_now()
    script_dir = Path(__file__).resolve().parent
    output_root = Path(os.environ.get("EXPERIMENT_RESULT_ROOT",
                                      str(script_dir / "result")))
    output_dir = output_root / "experiment3_behavioral_fatigue_equilibrium_sensitivity"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"experiment3_behavioral_fatigue_equilibrium_sensitivity_{timestamp}"

    log_path = output_dir / f"{prefix}_run_log.txt"
    parameter_path = output_dir / f"{prefix}_parameters.txt"
    summary_path = output_dir / f"{prefix}_summary.txt"
    json_path = output_dir / f"{prefix}_results.json"
    alpha_csv_path = output_dir / f"{prefix}_direct_effects_alpha.csv"
    delta_csv_path = output_dir / f"{prefix}_direct_effects_delta.csv"
    coupled_csv_path = output_dir / f"{prefix}_coupled_equilibrium_sensitivity.csv"
    fd_csv_path = output_dir / f"{prefix}_sensitivity_fd_validation.csv"
    checks_csv_path = output_dir / f"{prefix}_automatic_checks.csv"
    figure_dir = output_dir / f"run_{timestamp}"
    figure_dir.mkdir(exist_ok=False)
    figure_stem = figure_dir / "experiment3_behavioral_fatigue_equilibrium_sensitivity"

    LOG_HANDLE = open(log_path, "w", encoding="utf-8")
    active_font = configure_plot_font()

    try:
        log("=" * 88)
        log("Experiment 3: Behavioral Fatigue Equilibrium Effects and Total Sensitivity")
        log(f"Timestamp: {timestamp}")
        log(f"Output directory: {output_dir}")
        log(f"Python: {platform.python_version()}")
        log(f"NumPy: {np.__version__}")
        log(f"CPU count: {os.cpu_count()}")
        log(f"Parallel enabled: {ENABLE_CPU_PARALLEL}; requested workers: {MAX_WORKERS}")
        log(f"Requested plot font: {PLOT_FONT_REQUESTED}; active font: {active_font}")
        log("=" * 88)

        validate_parameters(BASE_PARAMS)
        log("[Stage 1/7] Solving the baseline endemic equilibrium...")
        baseline_eq = solve_endemic_equilibrium(dict(BASE_PARAMS))
        log(f"  x*={baseline_eq['x']}")
        log(f"  xbar*={baseline_eq['z']}")
        log(f"  y*=(a,b)={baseline_eq['y']}")
        log(f"  Theta*={baseline_eq['theta']}")
        log(f"  F*={baseline_eq['F']}; r*={baseline_eq['r']}; pi*={baseline_eq['pi']}")
        log(f"  reduced residual={baseline_eq['reduced_residual']:.3e}")
        log(f"  full ODE residual={baseline_eq['full_ode_residual']:.3e}")
        log(f"  contraction L={contraction_constant(BASE_PARAMS):.12f}")

        log("[Stage 2/7] Computing fixed-risk direct comparative statics...")
        alpha_rows = direct_alpha_rows(baseline_eq["theta"])
        delta_rows = direct_delta_rows(baseline_eq["theta"])
        log(f"  alpha direct rows={len(alpha_rows)}; delta direct rows={len(delta_rows)}")

        log("[Stage 3/7] Running four independent fully coupled parameter continuation scans...")
        coupled_rows = run_coupled_scans()
        log(f"  total fully coupled scan points={len(coupled_rows)}")

        log("[Stage 4/7] Validating Appendix C.5 derivatives by central finite differences...")
        fd_rows = finite_difference_validation(coupled_rows)
        log(f"  finite-difference validation points={len(fd_rows)}")

        log("[Stage 5/7] Running automatic mathematical and numerical checks...")
        checks, fd_max = run_checks(
            alpha_rows, delta_rows, coupled_rows, fd_rows,
            baseline_eq, baseline_eq["theta"]
        )
        passed = sum(1 for c in checks if c["passed"])
        log(f"  automatic checks: {passed}/{len(checks)}")
        for c in checks:
            log(f"  {'PASS' if c['passed'] else 'FAIL'} | {c['check']} | {c['detail']}")

        log("[Stage 6/7] Generating Figure 3...")
        make_figure3(alpha_rows, delta_rows, coupled_rows, fd_rows,
                     baseline_eq, active_font, figure_stem)

        log("[Stage 7/7] Saving timestamped CSV, TXT, JSON, PNG, PDF, and EPS outputs...")
        write_csv(alpha_csv_path, alpha_rows)
        write_csv(delta_csv_path, delta_rows)
        write_csv(coupled_csv_path, coupled_rows)
        write_csv(fd_csv_path, fd_rows)
        write_csv(checks_csv_path, checks)

        parameter_record = {
            "experiment": "Experiment 3: Equilibrium Effects, Saturation, and Total Sensitivity of Behavioral Fatigue",
            "timestamp": timestamp,
            "baseline_parameters": BASE_PARAMS,
            "direct_fixed_risk_alpha_grid": DIRECT_ALPHA_GRID.tolist(),
            "direct_fixed_risk_delta_grid": DIRECT_DELTA_GRID.tolist(),
            "fully_coupled_scan_multipliers": COUPLED_SCAN_MULTIPLIERS.tolist(),
            "finite_difference_relative_step": FINITE_DIFFERENCE_REL_STEP,
            "finite_difference_acceptance_tolerance": FD_ACCEPTANCE_TOL,
            "inner_fixed_point_tolerance": INNER_FP_TOL,
            "outer_equilibrium_residual_tolerance": OUTER_RESIDUAL_TOL,
            "parallel_enabled": ENABLE_CPU_PARALLEL,
            "max_workers": MAX_WORKERS,
            "requested_plot_font": PLOT_FONT_REQUESTED,
            "active_plot_font": active_font,
        }
        with open(parameter_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(parameter_record), ensure_ascii=False, indent=2))

        summary_lines = [
            "Experiment 3 Summary: Behavioral Fatigue Equilibrium Effects and Total Sensitivity",
            "=" * 88,
            f"Timestamp: {timestamp}",
            "",
            "[Baseline endemic equilibrium]",
            f"x* = {baseline_eq['x'].tolist()}",
            f"xbar* = {baseline_eq['z'].tolist()}",
            f"y*=(a,b) = {baseline_eq['y'].tolist()}",
            f"Theta* = {baseline_eq['theta'].tolist()}",
            f"F* = {baseline_eq['F'].tolist()}",
            f"r* = {baseline_eq['r'].tolist()}",
            f"pi* = {baseline_eq['pi'].tolist()}",
            f"Reduced residual = {baseline_eq['reduced_residual']:.6e}",
            f"Full ODE residual = {baseline_eq['full_ode_residual']:.6e}",
            f"Contraction constant L = {contraction_constant(BASE_PARAMS):.12f}",
            "",
            "[Fixed-risk direct effects]",
            "alpha_i increasing: F_i* increases, r_i* decreases, pi_i* increases.",
            "delta_i increasing: F_i* decreases, r_i* increases, pi_i* decreases.",
            "The fixed-risk second derivatives have the diminishing-marginal-effect signs specified in Section 3.5.",
            "",
            "[Fully coupled total sensitivity]",
            f"Number of parameter scan points = {len(coupled_rows)}",
            f"Number of central finite-difference validation points = {len(fd_rows)}",
            f"Maximum absolute analytic-vs-FD error across dx,dy,dz,dTheta,dr,dF,dpi = {fd_max:.6e}",
            "",
            "[Automatic verification]",
        ]
        summary_lines += [
            f"{'PASS' if c['passed'] else 'FAIL'} | {c['check']} | {c['detail']}"
            for c in checks
        ]
        summary_lines += [
            "",
            f"Checks passed: {passed}/{len(checks)}",
            "",
            "Interpretation boundaries:",
            "- Fixed-risk partial derivatives are conditional results; they are not the total derivatives of the fully coupled equilibrium.",
            "- The fully coupled total derivatives account for x*, mobility y*, xbar*, and Theta* readjustment.",
            "- The implicit-function formulas require L<1 and nonsingular J_H at the computed equilibrium.",
            "- Numerical continuation and finite differences validate the local sensitivity calculations; they do not replace the analytical implicit-function theorem.",
            "- This experiment concerns equilibrium comparative statics, not transient mobility rebound or local dynamical stability.",
        ]
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines))

        results = {
            "experiment_name": parameter_record["experiment"],
            "timestamp": timestamp,
            "model_conventions": {
                "resident_prevalence": "x_i",
                "geographical_effective_prevalence": "xbar_i",
                "risk_perception_equilibrium": "P_i*=xbar_i*",
                "mobility_fixed_point": "y*=(a*,b*)=(pi_12*,pi_21*)",
                "reduced_equilibrium": "H_i=gamma_i*x_i-(1-x_i)*lambda_i=0",
                "sensitivity_method": "Appendix C.5 implicit differentiation",
            },
            "baseline_parameters": BASE_PARAMS,
            "baseline_equilibrium": {
                "x": baseline_eq["x"], "xbar": baseline_eq["z"],
                "P": baseline_eq["P"], "y": baseline_eq["y"],
                "Theta": baseline_eq["theta"], "F": baseline_eq["F"],
                "r": baseline_eq["r"], "pi": baseline_eq["pi"],
                "chi": baseline_eq["chi"], "lambda": baseline_eq["lambda"],
                "reduced_residual": baseline_eq["reduced_residual"],
                "full_ode_residual": baseline_eq["full_ode_residual"],
                "inner_residual": baseline_eq["inner_residual"],
                "mobility_mismatch": baseline_eq["mobility_mismatch"],
            },
            "numerical_settings": parameter_record,
            "direct_effects_alpha": alpha_rows,
            "direct_effects_delta": delta_rows,
            "fully_coupled_parameter_sensitivity": coupled_rows,
            "finite_difference_validation": fd_rows,
            "verification_checks": checks,
            "maximum_analytic_vs_fd_error": fd_max,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": __import__("scipy").__version__,
                "matplotlib": matplotlib.__version__,
                "active_plot_font": active_font,
            },
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(results), f, ensure_ascii=False, indent=2)

        elapsed = time.time() - start
        log(f"Elapsed seconds: {elapsed:.2f}")
        log(f"Summary: {summary_path}")
        log(f"Results JSON: {json_path}")
        log(f"Figure: {figure_stem}.png/.pdf/.eps")
        log("=" * 88)

        if passed != len(checks):
            log("WARNING: One or more checks failed. Do not treat Experiment 3 as accepted yet.")
        else:
            log("All automatic checks passed.")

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
