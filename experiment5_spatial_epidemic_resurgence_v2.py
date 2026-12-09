# -*- coding: utf-8 -*-
"""
Experiment 5 (Second-round version)
Behavioral-fatigue-driven mobility rebound and spatial redistribution of infection burden

本版本在原实验5基础上增加：
1. 固定算术平均传播率的二维配对扫描（Full fatigue vs fatigue-free adaptive）；
2. 固定 R0 的空间异质性配对扫描；
3. 居民来源 -> 地理感染发生地的 2x2 累计感染事件矩阵；
4. 两个斑块疲劳积累率 alpha_1、alpha_2 的非对称扫描；
5. 相同初始感染率的稳健性检验；
6. 按地理在场人口时间标准化的感染事件率（每1000人日）。

模型状态变量：Y=(x1,x2,P1,P2,F1,F2)。
x_i：斑块i居民感染率；xbar_j：地理区域j内所有在场人员的有效感染率。

三个模型：
- full: 完整行为疲劳模型；
- fatigue_free: alpha_1=alpha_2=0，但保留风险感知驱动的适应性出行；
- no_response: eta_1=eta_2=0，出行比例固定为 q_i。

运行：
    pip install numpy scipy matplotlib
    python experiment5_spatial_epidemic_resurgence_v2.py

快速测试：
    Windows PowerShell: $env:EXPERIMENT5_QUICK_TEST='1'; python experiment5_spatial_epidemic_resurgence_v2.py
    Linux/macOS: EXPERIMENT5_QUICK_TEST=1 python experiment5_spatial_epidemic_resurgence_v2.py

正式运行前将 EXPERIMENT5_QUICK_TEST 设为 0 或删除该环境变量。

调整扫描分辨率：
    在第 1 节搜索“扫描分辨率设置”。增大所需扫描轴的点数，
    并将 EXPERIMENT5_QUICK_TEST 和 EXPERIMENT5_REFERENCE_GRID 设为 0 或删除。
    原论文节点会并入加密网格，实际点数见运行目录中的 *_parameters.json。
    N_DENSE_SCAN_POINTS 仅控制每条轨迹的时间输出点数。

每张图同时输出 PDF、PNG、EPS，面板标题按从左到右、从上到下编号。
"""

# =============================================================================
# 0. Imports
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
from string import ascii_lowercase
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.signal import find_peaks

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb


# =============================================================================
# 1. Centralized configuration
# =============================================================================
BASE_PARAMS = {
    "N1": 12000.0, "N2": 8000.0,
    "beta1": 0.42, "beta2": 0.30,
    "gamma1": 0.15, "gamma2": 0.13,
    "sigma1": 0.35, "sigma2": 0.28,
    "KP": 0.25, "omega": 0.65,
    "alpha1": 0.20, "alpha2": 0.25,
    "delta1": 0.10, "delta2": 0.12,
    "q1": 0.18, "q2": 0.12,
    "eta1": 0.85, "eta2": 0.75,
}

# 原始固定算术平均传播率扫描：beta1/beta2=r_beta, (beta1+beta2)/2=0.36
BETA_ARITHMETIC_MEAN = 0.36
R_BETA_MIN, R_BETA_MAX = 1.0, 2.5
C_ALPHA_MIN, C_ALPHA_MAX = 0.0, 2.0

# R0匹配目标取基准模型的R0；common beta multiplier不改变r_beta
R0_TARGET = 2.5784858826698214

# 原始等感染人数方案：两个种子位置均为总人口的0.5%=100人
INITIAL_TOTAL_FRACTION = 0.005
INITIAL_INFECTED_COUNT = INITIAL_TOTAL_FRACTION * (BASE_PARAMS["N1"] + BASE_PARAMS["N2"])
# 新增等初始感染率方案：种子斑块均为0.5%
INITIAL_PATCH_PREVALENCE = 0.005

T_START, T_END = 0.0, 240.0
N_BASE_POINTS = 2401
N_SCAN_POINTS = 801
N_FINE_POINTS = 4801
ODE_METHOD = "DOP853"
ODE_RTOL, ODE_ATOL, ODE_MAX_STEP = 1.0e-9, 1.0e-11, 0.10
SCAN_RTOL, SCAN_ATOL, SCAN_MAX_STEP = 2.0e-8, 2.0e-10, 0.80
FINE_RTOL, FINE_ATOL, FINE_MAX_STEP = 1.0e-11, 1.0e-13, 0.05

# 第二峰为操作性数值判据，不是数学定理
PEAK_PROMINENCE_THRESHOLDS = (0.02, 0.05, 0.10)
MIN_FIRST_PEAK_TIME = 1.0
MIN_PEAK_SEPARATION = 3.0
MIN_FIRST_PEAK_TO_VALLEY_DECLINE = 0.05

MOBILITY_DERIVATIVE_EPS = 1.0e-9
MIN_REBOUND_DURATION = 0.50
IDENTITY_TOL = 1.0e-6
FEASIBILITY_TOL = 2.0e-8
NUMERICAL_ROBUSTNESS_TOL = 5.0e-4

# 生产网格：与上一轮196个参数-初始位置组合保持一致
R_GRID_2D_PRODUCTION = np.unique(np.concatenate([
    np.linspace(R_BETA_MIN, R_BETA_MAX, 13), np.array([1.4, 2.0])
]))
C_GRID_PRODUCTION = np.linspace(C_ALPHA_MIN, C_ALPHA_MAX, 7)
# R0匹配扫描：增加中间点，保留r_beta=1.4基准点
R_GRID_R0_PRODUCTION = np.unique(np.concatenate([
    np.linspace(R_BETA_MIN, R_BETA_MAX, 15), np.array([1.4, 2.0])
]))
# 非对称疲劳扫描：alpha_i=c_alpha_i*alpha_i_baseline
C_ALPHA_ASYM_PRODUCTION = np.linspace(0.0, 2.0, 5)

# 扫描分辨率设置：修改下列四个数即可调整默认加密网格。
# 网格合并后仍保留原论文节点，实际节点数以输出参数 JSON 为准。
N_FIXED_MEAN_RATIO_POINTS = 100          # 固定均值扫描：传播率比值轴
N_FIXED_MEAN_FATIGUE_POINTS = 50        # 固定均值扫描：共用疲劳倍率轴
N_R0_MATCHED_RATIO_POINTS = 100          # 固定 R0 扫描：传播率比值轴
N_ASYMMETRIC_FATIGUE_POINTS = 50        # 非对称疲劳扫描：每个斑块的疲劳倍率轴
N_DENSE_SCAN_POINTS = 2401             # 每条扫描轨迹的时间输出点数，240 天内步长为 0.10 天

# 设置为 1 时复现原论文网格；快速测试模式优先于原网格和加密网格。
REFERENCE_GRID = os.environ.get("EXPERIMENT5_REFERENCE_GRID", "0") == "1"
EXPERIMENT_NAME = "experiment5_spatial_epidemic_resurgence"
QUICK_TEST_MODE = os.environ.get("EXPERIMENT5_QUICK_TEST", "0") == "1"
ENABLE_CPU_PARALLEL = True
MAX_WORKERS = min(8, os.cpu_count() or 1)

PLOT_FONT_REQUESTED = "Times New Roman"
PLOT_DPI = 600
LOG_HANDLE = None

MODEL_LABELS = {
    "full": "Full fatigue",
    "fatigue_free": "Fatigue-free adaptive mobility",
    "no_response": "No behavioral response",
}
SEED_PATCH = {"high": "Patch 1", "low": "Patch 2"}
SEED_LABELS = {"high": "High-transmission patch seeding", "low": "Low-transmission patch seeding"}


# =============================================================================
# 2. Logging, CSV/JSON helpers, plotting configuration
# =============================================================================
def log(message):
    global LOG_HANDLE
    s = str(message)
    print(s, flush=True)
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(s + "\n")
        LOG_HANDLE.flush()


def timestamp_now():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def configure_plot_font():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    active = PLOT_FONT_REQUESTED if PLOT_FONT_REQUESTED in installed else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [active],
        "mathtext.fontset": "stix", "axes.unicode_minus": False,
        "font.size": 10.0, "axes.labelsize": 10.0, "axes.titlesize": 11.0,
        "legend.fontsize": 8.8, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
        "text.color": "black", "axes.labelcolor": "black",
        "axes.titlecolor": "black", "axes.edgecolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "axes.facecolor": "none", "figure.facecolor": "none",
        "savefig.facecolor": "none", "savefig.edgecolor": "none",
        "savefig.transparent": True,
    })
    return active


def write_csv(path, rows):
    if not rows:
        return
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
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
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def save_figure(fig, path_no_suffix):
    # 同一张图导出三种格式。EPS 使用白底，避免 PostScript 的透明度限制。
    fig.savefig(str(path_no_suffix) + ".pdf", transparent=True,
                bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(path_no_suffix) + ".png", dpi=PLOT_DPI, transparent=True,
                bbox_inches="tight", pad_inches=0.04)
    fig.savefig(str(path_no_suffix) + ".eps", format="eps", dpi=PLOT_DPI,
                transparent=False, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# =============================================================================
# 3. Parameter construction and next-generation R0
# =============================================================================
def validate_parameters(p):
    for key in ("N1", "N2", "beta1", "beta2", "gamma1", "gamma2", "sigma1", "sigma2"):
        if p[key] <= 0:
            raise ValueError(f"Parameter {key} must be positive.")
    if not (0.0 < p["q1"] < 1.0 and 0.0 < p["q2"] < 1.0):
        raise ValueError("q1 and q2 must lie in (0,1).")
    if not (0.0 <= p["eta1"] <= 1.0 and 0.0 <= p["eta2"] <= 1.0):
        raise ValueError("eta1 and eta2 must lie in [0,1].")
    if not (0.0 <= p["omega"] <= 1.0):
        raise ValueError("omega must lie in [0,1].")


def parameters_for_heterogeneity(r_beta, c_alpha=1.0):
    p = dict(BASE_PARAMS)
    p["beta1"] = 2.0 * BETA_ARITHMETIC_MEAN * r_beta / (1.0 + r_beta)
    p["beta2"] = 2.0 * BETA_ARITHMETIC_MEAN / (1.0 + r_beta)
    p["alpha1"] = BASE_PARAMS["alpha1"] * c_alpha
    p["alpha2"] = BASE_PARAMS["alpha2"] * c_alpha
    validate_parameters(p)
    return p


def parameters_for_r0_matched(r_beta, target_R0=R0_TARGET):
    p = parameters_for_heterogeneity(r_beta, 1.0)
    R0_unmatched = compute_R0(p)
    multiplier = target_R0 / R0_unmatched
    p["beta1"] *= multiplier
    p["beta2"] *= multiplier
    validate_parameters(p)
    return p, R0_unmatched, multiplier


def parameters_for_asymmetric_fatigue(c_alpha1, c_alpha2):
    p = dict(BASE_PARAMS)
    p["alpha1"] = BASE_PARAMS["alpha1"] * c_alpha1
    p["alpha2"] = BASE_PARAMS["alpha2"] * c_alpha2
    validate_parameters(p)
    return p


def compute_R0(p):
    """R0 from the manuscript's next-generation matrix at disease-free mobility pi_ij=q_i."""
    q1, q2 = p["q1"], p["q2"]
    Pi0 = np.array([[1.0 - q1, q1], [q2, 1.0 - q2]], dtype=float)
    N = np.array([p["N1"], p["N2"]], dtype=float)
    Ngeo0 = Pi0.T @ N
    A = (Pi0 @ np.diag([p["beta1"], p["beta2"]])
         @ np.diag(1.0 / Ngeo0) @ Pi0.T @ np.diag(N))
    K = A @ np.diag([1.0 / p["gamma1"], 1.0 / p["gamma2"]])
    return float(np.max(np.abs(np.linalg.eigvals(K))))


# =============================================================================
# 4. Initial conditions
# =============================================================================
def initial_state(seed, p, mode="equal_count"):
    if mode == "equal_count":
        n0 = INITIAL_INFECTED_COUNT
        x1 = n0 / p["N1"] if seed == "high" else 0.0
        x2 = n0 / p["N2"] if seed == "low" else 0.0
    elif mode == "equal_prevalence":
        x1 = INITIAL_PATCH_PREVALENCE if seed == "high" else 0.0
        x2 = INITIAL_PATCH_PREVALENCE if seed == "low" else 0.0
    else:
        raise ValueError("Initial-condition mode must be equal_count or equal_prevalence.")
    return np.array([x1, x2, 0.0, 0.0, 0.0, 0.0], dtype=float)


# =============================================================================
# 5. Six-dimensional ODE and derived geographical quantities
# =============================================================================
def effective_prevalence(pi12, pi21, x1, x2, p):
    Ngeo1 = (1.0 - pi12) * p["N1"] + pi21 * p["N2"]
    Ngeo2 = pi12 * p["N1"] + (1.0 - pi21) * p["N2"]
    xbar1 = ((1.0 - pi12) * p["N1"] * x1 + pi21 * p["N2"] * x2) / Ngeo1
    xbar2 = (pi12 * p["N1"] * x1 + (1.0 - pi21) * p["N2"] * x2) / Ngeo2
    return xbar1, xbar2, Ngeo1, Ngeo2


def behavior_parameters(p, model):
    if model == "full":
        return p["eta1"], p["eta2"], p["alpha1"], p["alpha2"]
    if model == "fatigue_free":
        return p["eta1"], p["eta2"], 0.0, 0.0
    if model == "no_response":
        return 0.0, 0.0, p["alpha1"], p["alpha2"]
    raise ValueError(f"Unknown model: {model}")


def ode_rhs(t, Y, p, model):
    x1, x2, P1, P2, F1, F2 = Y
    eta1, eta2, alpha1, alpha2 = behavior_parameters(p, model)
    phi1 = P1 / (p["KP"] + P1)
    phi2 = P2 / (p["KP"] + P2)
    Theta12 = p["omega"] * phi1 + (1.0 - p["omega"]) * phi2
    Theta21 = (1.0 - p["omega"]) * phi1 + p["omega"] * phi2
    r12 = eta1 * (1.0 - F1) * Theta12
    r21 = eta2 * (1.0 - F2) * Theta21
    pi12 = p["q1"] * (1.0 - r12)
    pi21 = p["q2"] * (1.0 - r21)
    xbar1, xbar2, _, _ = effective_prevalence(pi12, pi21, x1, x2, p)
    lam1 = (1.0 - pi12) * p["beta1"] * xbar1 + pi12 * p["beta2"] * xbar2
    lam2 = pi21 * p["beta1"] * xbar1 + (1.0 - pi21) * p["beta2"] * xbar2
    dx1 = (1.0 - x1) * lam1 - p["gamma1"] * x1
    dx2 = (1.0 - x2) * lam2 - p["gamma2"] * x2
    dP1 = p["sigma1"] * (xbar1 - P1)
    dP2 = p["sigma2"] * (xbar2 - P2)
    dF1 = alpha1 * r12 - p["delta1"] * F1
    dF2 = alpha2 * r21 - p["delta2"] * F2
    return np.array([dx1, dx2, dP1, dP2, dF1, dF2], dtype=float)


def derive_trajectory(t, Y, p, model):
    x1, x2, P1, P2, F1, F2 = Y
    eta1, eta2, alpha1, alpha2 = behavior_parameters(p, model)
    phi1 = P1 / (p["KP"] + P1)
    phi2 = P2 / (p["KP"] + P2)
    phi1p = p["KP"] / (p["KP"] + P1) ** 2
    phi2p = p["KP"] / (p["KP"] + P2) ** 2
    Theta12 = p["omega"] * phi1 + (1.0 - p["omega"]) * phi2
    Theta21 = (1.0 - p["omega"]) * phi1 + p["omega"] * phi2
    r12 = eta1 * (1.0 - F1) * Theta12
    r21 = eta2 * (1.0 - F2) * Theta21
    pi12 = p["q1"] * (1.0 - r12)
    pi21 = p["q2"] * (1.0 - r21)

    Ngeo1 = (1.0 - pi12) * p["N1"] + pi21 * p["N2"]
    Ngeo2 = pi12 * p["N1"] + (1.0 - pi21) * p["N2"]
    xbar1 = ((1.0 - pi12) * p["N1"] * x1 + pi21 * p["N2"] * x2) / Ngeo1
    xbar2 = (pi12 * p["N1"] * x1 + (1.0 - pi21) * p["N2"] * x2) / Ngeo2

    G1, G2 = p["beta1"] * xbar1, p["beta2"] * xbar2
    Sgeo1 = (1.0 - pi12) * p["N1"] * (1.0 - x1) + pi21 * p["N2"] * (1.0 - x2)
    Sgeo2 = pi12 * p["N1"] * (1.0 - x1) + (1.0 - pi21) * p["N2"] * (1.0 - x2)
    Inc_geo1, Inc_geo2 = G1 * Sgeo1, G2 * Sgeo2

    # Home-origin -> geographical infection-location incidence matrix.
    Inc_h1_g1 = p["N1"] * (1.0 - x1) * (1.0 - pi12) * G1
    Inc_h1_g2 = p["N1"] * (1.0 - x1) * pi12 * G2
    Inc_h2_g1 = p["N2"] * (1.0 - x2) * pi21 * G1
    Inc_h2_g2 = p["N2"] * (1.0 - x2) * (1.0 - pi21) * G2
    Inc_res1 = Inc_h1_g1 + Inc_h1_g2
    Inc_res2 = Inc_h2_g1 + Inc_h2_g2
    Inc_total = Inc_res1 + Inc_res2

    dP1 = p["sigma1"] * (xbar1 - P1)
    dP2 = p["sigma2"] * (xbar2 - P2)
    dTheta12 = p["omega"] * phi1p * dP1 + (1.0 - p["omega"]) * phi2p * dP2
    dTheta21 = (1.0 - p["omega"]) * phi1p * dP1 + p["omega"] * phi2p * dP2
    dF1 = alpha1 * r12 - p["delta1"] * F1
    dF2 = alpha2 * r21 - p["delta2"] * F2
    Mfat12 = p["q1"] * eta1 * Theta12 * dF1
    Mfat21 = p["q2"] * eta2 * Theta21 * dF2
    Mrisk12 = -p["q1"] * eta1 * (1.0 - F1) * dTheta12
    Mrisk21 = -p["q2"] * eta2 * (1.0 - F2) * dTheta21
    dpi12, dpi21 = Mfat12 + Mrisk12, Mfat21 + Mrisk21

    # Integrate each of the four source-location channels and geographical person-time.
    cumulative = {}
    for key, values in {
        "h1_g1": Inc_h1_g1, "h1_g2": Inc_h1_g2,
        "h2_g1": Inc_h2_g1, "h2_g2": Inc_h2_g2,
        "geo1": Inc_geo1, "geo2": Inc_geo2,
        "res1": Inc_res1, "res2": Inc_res2, "total": Inc_total,
        "Ngeo1": Ngeo1, "Ngeo2": Ngeo2,
        "Sgeo1": Sgeo1, "Sgeo2": Sgeo2,
        "G1": G1, "G2": G2,
    }.items():
        cumulative[key] = cumulative_trapezoid(values, t, initial=0.0)

    # Source decomposition of effective prevalence, retained for auditability.
    xbar1_h1 = (1.0 - pi12) * p["N1"] * x1 / Ngeo1
    xbar1_h2 = pi21 * p["N2"] * x2 / Ngeo1
    xbar2_h1 = pi12 * p["N1"] * x1 / Ngeo2
    xbar2_h2 = (1.0 - pi21) * p["N2"] * x2 / Ngeo2

    return {
        "x1": x1, "x2": x2, "P1": P1, "P2": P2, "F1": F1, "F2": F2,
        "xbar1": xbar1, "xbar2": xbar2,
        "Ngeo1": Ngeo1, "Ngeo2": Ngeo2,
        "Sgeo1": Sgeo1, "Sgeo2": Sgeo2,
        "xbar1_h1": xbar1_h1, "xbar1_h2": xbar1_h2,
        "xbar2_h1": xbar2_h1, "xbar2_h2": xbar2_h2,
        "G1": G1, "G2": G2,
        "Theta12": Theta12, "Theta21": Theta21,
        "dTheta12": dTheta12, "dTheta21": dTheta21,
        "r12": r12, "r21": r21, "pi12": pi12, "pi21": pi21,
        "dF1": dF1, "dF2": dF2,
        "Mfat12": Mfat12, "Mfat21": Mfat21,
        "Mrisk12": Mrisk12, "Mrisk21": Mrisk21,
        "dpi12": dpi12, "dpi21": dpi21,
        "Inc_h1_g1": Inc_h1_g1, "Inc_h1_g2": Inc_h1_g2,
        "Inc_h2_g1": Inc_h2_g1, "Inc_h2_g2": Inc_h2_g2,
        "Inc_res1": Inc_res1, "Inc_res2": Inc_res2, "Inc_total": Inc_total,
        "Inc_geo1": Inc_geo1, "Inc_geo2": Inc_geo2,
        "Cum": cumulative,
    }


def integrate_trajectory(seed, model, p, n_points=N_BASE_POINTS,
                         initial_mode="equal_count", rtol=ODE_RTOL,
                         atol=ODE_ATOL, max_step=ODE_MAX_STEP):
    t_eval = np.linspace(T_START, T_END, int(n_points))
    y0 = initial_state(seed, p, initial_mode)
    sol = solve_ivp(lambda t, y: ode_rhs(t, y, p, model),
                    (T_START, T_END), y0, method=ODE_METHOD,
                    t_eval=t_eval, rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(f"ODE failed ({seed}/{model}/{initial_mode}): {sol.message}")
    d = derive_trajectory(sol.t, sol.y, p, model)
    return {"seed": seed, "model": model, "parameters": dict(p),
            "initial_mode": initial_mode, "initial_state": y0,
            "t": sol.t, "Y": sol.y, "d": d, "nfev": int(sol.nfev)}


# =============================================================================
# 6. Peak detection and fatigue-driven mobility rebound
# =============================================================================
def detect_second_peak(t, y, prominence_fraction=0.05):
    t, y = np.asarray(t), np.asarray(y)
    empty = {"first_peak_exists": False, "second_peak_exists": False,
             "first_peak_time": None, "first_peak_height": None,
             "valley_time": None, "valley_height": None,
             "second_peak_time": None, "second_peak_height": None,
             "decline_fraction": None, "second_peak_prominence_fraction": None}
    if len(t) < 10 or not np.all(np.isfinite(y)):
        return empty
    dt = float(np.median(np.diff(t)))
    distance = max(1, int(round(MIN_PEAK_SEPARATION / dt)))
    peaks, _ = find_peaks(y, distance=distance)
    peaks = peaks[t[peaks] >= MIN_FIRST_PEAK_TIME]
    if len(peaks) == 0:
        return empty
    first = int(peaks[0])
    first_height = float(y[first])
    troughs, _ = find_peaks(-y[first + 1:], distance=max(1, int(round(1.0 / dt))))
    troughs = troughs + first + 1
    out = dict(empty)
    out.update({"first_peak_exists": True, "first_peak_time": float(t[first]),
                "first_peak_height": first_height})
    for valley in troughs:
        decline = (first_height - float(y[valley])) / max(first_height, 1.0e-14)
        if decline < MIN_FIRST_PEAK_TO_VALLEY_DECLINE:
            continue
        for second in peaks[peaks > valley]:
            if t[second] - t[first] < MIN_PEAK_SEPARATION:
                continue
            rise = (float(y[second]) - float(y[valley])) / max(first_height, 1.0e-14)
            if rise >= prominence_fraction:
                out.update({"second_peak_exists": True,
                            "valley_time": float(t[valley]),
                            "valley_height": float(y[valley]),
                            "second_peak_time": float(t[second]),
                            "second_peak_height": float(y[second]),
                            "decline_fraction": float(decline),
                            "second_peak_prominence_fraction": float(rise)})
                return out
    return out


def longest_true_interval(mask, t):
    mask = np.asarray(mask, dtype=bool)
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        return {"exists": False, "duration": 0.0, "start": None, "end": None}
    splits = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
    dt = float(np.median(np.diff(t)))
    intervals = [{"start": float(t[z[0]]), "end": float(t[z[-1]]),
                  "duration": float(t[z[-1]] - t[z[0]] + dt)} for z in splits if len(z)]
    best = max(intervals, key=lambda a: a["duration"])
    return {"exists": best["duration"] >= MIN_REBOUND_DURATION, **best}


def mobility_metrics(result):
    d, t = result["d"], result["t"]
    route_records = {}
    for route, dpi, mfat, dF in [
        ("12", d["dpi12"], d["Mfat12"], d["dF1"]),
        ("21", d["dpi21"], d["Mfat21"], d["dF2"]),
    ]:
        mask = (dpi > MOBILITY_DERIVATIVE_EPS) & (mfat > 0.0) & (dF > 0.0)
        route_records[route] = longest_true_interval(mask, t)
    return {
        "route12_fatigue_rebound": route_records["12"]["exists"],
        "route21_fatigue_rebound": route_records["21"]["exists"],
        "fatigue_driven_rebound": bool(route_records["12"]["exists"] or route_records["21"]["exists"]),
        "route12_rebound_duration": route_records["12"]["duration"],
        "route21_rebound_duration": route_records["21"]["duration"],
        "route12_rebound_start": route_records["12"]["start"],
        "route21_rebound_start": route_records["21"]["start"],
        "route12_rebound_end": route_records["12"]["end"],
        "route21_rebound_end": route_records["21"]["end"],
        "pi12_min": float(np.min(d["pi12"])),
        "pi21_min": float(np.min(d["pi21"])),
        "pi12_rebound_amplitude": float(np.max(d["pi12"][np.argmin(d["pi12"]):]) - np.min(d["pi12"])),
        "pi21_rebound_amplitude": float(np.max(d["pi21"][np.argmin(d["pi21"]):]) - np.min(d["pi21"])),
    }


def late_accumulation_rows(full, free):
    """逐地点记录两条路线反弹都结束后的有符号累计差异。"""
    metrics = mobility_metrics(full)
    if not (metrics["route12_fatigue_rebound"] and metrics["route21_fatigue_rebound"]):
        return []
    end12 = metrics["route12_rebound_end"]
    end21 = metrics["route21_rebound_end"]
    cutoff = max(end12, end21)
    index = int(np.searchsorted(full["t"], cutoff))
    rows = []
    for key in ("geo1", "geo2"):
        difference = full["d"]["Cum"][key] - free["d"]["Cum"][key]
        total = float(difference[-1])
        late = total - float(difference[index])
        rows.append({"seed": full["seed"], "location": key, "route12_end": end12,
                     "route21_end": end21, "cutoff": cutoff, "delta_at_end": total,
                     "delta_at_cutoff": float(difference[index]), "late_delta": late,
                     "late_fraction": late / total if total != 0 else None})
    return rows


def peak_bundle(result, threshold=0.05):
    d, t = result["d"], result["t"]
    return {
        "global": detect_second_peak(t, d["Inc_total"], threshold),
        "geo1": detect_second_peak(t, d["Inc_geo1"], threshold),
        "geo2": detect_second_peak(t, d["Inc_geo2"], threshold),
    }


def classify_resurgence(mob, peaks):
    fatigue = bool(mob["fatigue_driven_rebound"])
    global2 = bool(peaks["global"]["second_peak_exists"])
    high2 = bool(peaks["geo1"]["second_peak_exists"])
    low2 = bool(peaks["geo2"]["second_peak_exists"])
    if not fatigue and not (global2 or high2 or low2):
        label = "No fatigue rebound and no second peak"
    elif fatigue and not (global2 or high2 or low2):
        label = "Fatigue rebound without second peak"
    elif fatigue and high2 and not low2:
        label = "Fatigue rebound with high-patch second peak"
    elif fatigue and low2 and not high2:
        label = "Fatigue rebound with low-patch second peak"
    elif fatigue and high2 and low2:
        label = "Fatigue rebound with both-patch second peaks"
    elif not fatigue and (global2 or high2 or low2):
        label = "Second peak without fatigue rebound"
    else:
        label = "Other mixed resurgence pattern"
    return {"fatigue_driven_rebound": fatigue,
            "global_second_peak": global2,
            "high_patch_second_peak": high2,
            "low_patch_second_peak": low2,
            "resurgence_classification": label}


# =============================================================================
# 7. Source-location matrix, paired contrasts and validation
# =============================================================================
def cumulative_matrix(result):
    C = result["d"]["Cum"]
    return np.array([[C["h1_g1"][-1], C["h1_g2"][-1]],
                     [C["h2_g1"][-1], C["h2_g2"][-1]]], dtype=float)


def person_time_rates(result):
    """Population-time and susceptible-time standardized geographical incidence rates."""
    C = result["d"]["Cum"]
    mat = cumulative_matrix(result)
    pt1, pt2 = float(C["Ngeo1"][-1]), float(C["Ngeo2"][-1])
    spt1, spt2 = float(C["Sgeo1"][-1]), float(C["Sgeo2"][-1])
    cgeo1, cgeo2 = float(mat[:, 0].sum()), float(mat[:, 1].sum())
    return {
        "person_time_geo1": pt1, "person_time_geo2": pt2,
        "susceptible_person_time_geo1": spt1,
        "susceptible_person_time_geo2": spt2,
        "rate_geo1_per_1000_person_days": 1000.0 * cgeo1 / pt1,
        "rate_geo2_per_1000_person_days": 1000.0 * cgeo2 / pt2,
        "rate_geo1_per_1000_susceptible_person_days": 1000.0 * cgeo1 / spt1,
        "rate_geo2_per_1000_susceptible_person_days": 1000.0 * cgeo2 / spt2,
    }


def pair_summary(full, free, design, r_beta=None, c_alpha=None,
                 c_alpha1=None, c_alpha2=None):
    p = full["parameters"]
    Mf, M0 = cumulative_matrix(full), cumulative_matrix(free)
    dM = Mf - M0
    cf, c0 = person_time_rates(full), person_time_rates(free)
    mob = mobility_metrics(full)
    peaks_f, peaks_0 = peak_bundle(full), peak_bundle(free)
    cls = classify_resurgence(mob, peaks_f)
    # Matrix rows: home resident origin; columns: geographical infection location.
    row = {
        "scan_design": design, "seed": full["seed"],
        "initial_mode": full["initial_mode"],
        "r_beta": (p["beta1"] / p["beta2"]) if r_beta is None else r_beta,
        "beta1": p["beta1"], "beta2": p["beta2"],
        "R0": compute_R0(p),
        "c_alpha": c_alpha, "c_alpha1": c_alpha1, "c_alpha2": c_alpha2,
        "alpha1": p["alpha1"], "alpha2": p["alpha2"],
        "initial_x1": float(full["initial_state"][0]),
        "initial_x2": float(full["initial_state"][1]),
        "initial_infected_count": float(p["N1"] * full["initial_state"][0]
                                         + p["N2"] * full["initial_state"][1]),
        "C_full_h1_g1": Mf[0, 0], "C_full_h1_g2": Mf[0, 1],
        "C_full_h2_g1": Mf[1, 0], "C_full_h2_g2": Mf[1, 1],
        "C_free_h1_g1": M0[0, 0], "C_free_h1_g2": M0[0, 1],
        "C_free_h2_g1": M0[1, 0], "C_free_h2_g2": M0[1, 1],
        "delta_C_h1_g1": dM[0, 0], "delta_C_h1_g2": dM[0, 1],
        "delta_C_h2_g1": dM[1, 0], "delta_C_h2_g2": dM[1, 1],
        "delta_C_resident1": float(dM[0, :].sum()),
        "delta_C_resident2": float(dM[1, :].sum()),
        "delta_C_geo1": float(dM[:, 0].sum()),
        "delta_C_geo2": float(dM[:, 1].sum()),
        "delta_C_total": float(dM.sum()),
        "C_full_geo1": float(Mf[:, 0].sum()),
        "C_full_geo2": float(Mf[:, 1].sum()),
        "C_free_geo1": float(M0[:, 0].sum()),
        "C_free_geo2": float(M0[:, 1].sum()),
        "delta_C_geo1_pct": 100.0 * float(dM[:, 0].sum()) / max(float(M0[:, 0].sum()), 1.0e-14),
        "delta_C_geo2_pct": 100.0 * float(dM[:, 1].sum()) / max(float(M0[:, 1].sum()), 1.0e-14),
        "delta_C_total_pct": 100.0 * float(dM.sum()) / max(float(M0.sum()), 1.0e-14),
        "person_time_full_geo1": cf["person_time_geo1"],
        "person_time_full_geo2": cf["person_time_geo2"],
        "person_time_free_geo1": c0["person_time_geo1"],
        "person_time_free_geo2": c0["person_time_geo2"],
        "susceptible_person_time_full_geo1": cf["susceptible_person_time_geo1"],
        "susceptible_person_time_full_geo2": cf["susceptible_person_time_geo2"],
        "susceptible_person_time_free_geo1": c0["susceptible_person_time_geo1"],
        "susceptible_person_time_free_geo2": c0["susceptible_person_time_geo2"],
        "delta_person_time_geo1": cf["person_time_geo1"] - c0["person_time_geo1"],
        "delta_person_time_geo2": cf["person_time_geo2"] - c0["person_time_geo2"],
        "rate_full_geo1_per_1000_person_days": cf["rate_geo1_per_1000_person_days"],
        "rate_full_geo2_per_1000_person_days": cf["rate_geo2_per_1000_person_days"],
        "rate_free_geo1_per_1000_person_days": c0["rate_geo1_per_1000_person_days"],
        "rate_free_geo2_per_1000_person_days": c0["rate_geo2_per_1000_person_days"],
        "delta_rate_geo1_per_1000_person_days": cf["rate_geo1_per_1000_person_days"] - c0["rate_geo1_per_1000_person_days"],
        "delta_rate_geo2_per_1000_person_days": cf["rate_geo2_per_1000_person_days"] - c0["rate_geo2_per_1000_person_days"],
        "rate_full_geo1_per_1000_susceptible_person_days": cf["rate_geo1_per_1000_susceptible_person_days"],
        "rate_full_geo2_per_1000_susceptible_person_days": cf["rate_geo2_per_1000_susceptible_person_days"],
        "rate_free_geo1_per_1000_susceptible_person_days": c0["rate_geo1_per_1000_susceptible_person_days"],
        "rate_free_geo2_per_1000_susceptible_person_days": c0["rate_geo2_per_1000_susceptible_person_days"],
        "delta_rate_geo1_per_1000_susceptible_person_days": cf["rate_geo1_per_1000_susceptible_person_days"] - c0["rate_geo1_per_1000_susceptible_person_days"],
        "delta_rate_geo2_per_1000_susceptible_person_days": cf["rate_geo2_per_1000_susceptible_person_days"] - c0["rate_geo2_per_1000_susceptible_person_days"],
        "fatigue_driven_rebound": mob["fatigue_driven_rebound"],
        "route12_rebound_duration": mob["route12_rebound_duration"],
        "route21_rebound_duration": mob["route21_rebound_duration"],
        "full_global_second_peak": peaks_f["global"]["second_peak_exists"],
        "full_geo1_second_peak": peaks_f["geo1"]["second_peak_exists"],
        "full_geo2_second_peak": peaks_f["geo2"]["second_peak_exists"],
        "free_global_second_peak": peaks_0["global"]["second_peak_exists"],
        "free_geo1_second_peak": peaks_0["geo1"]["second_peak_exists"],
        "free_geo2_second_peak": peaks_0["geo2"]["second_peak_exists"],
        **cls,
        "full_global_second_peak_2pct": detect_second_peak(full["t"], full["d"]["Inc_total"], 0.02)["second_peak_exists"],
        "full_global_second_peak_5pct": peaks_f["global"]["second_peak_exists"],
        "full_global_second_peak_10pct": detect_second_peak(full["t"], full["d"]["Inc_total"], 0.10)["second_peak_exists"],
        "full_geo1_second_peak_2pct": detect_second_peak(full["t"], full["d"]["Inc_geo1"], 0.02)["second_peak_exists"],
        "full_geo1_second_peak_5pct": peaks_f["geo1"]["second_peak_exists"],
        "full_geo1_second_peak_10pct": detect_second_peak(full["t"], full["d"]["Inc_geo1"], 0.10)["second_peak_exists"],
        "full_geo2_second_peak_2pct": detect_second_peak(full["t"], full["d"]["Inc_geo2"], 0.02)["second_peak_exists"],
        "full_geo2_second_peak_5pct": peaks_f["geo2"]["second_peak_exists"],
        "full_geo2_second_peak_10pct": detect_second_peak(full["t"], full["d"]["Inc_geo2"], 0.10)["second_peak_exists"],
        "feasible_full": validate_trajectory(full)["feasible"],
        "feasible_fatigue_free": validate_trajectory(free)["feasible"],
    }
    return row


def validate_trajectory(result):
    p, d, Y = result["parameters"], result["d"], result["Y"]
    err = {}
    err["geo_prevalence_source_decomposition"] = max(
        float(np.max(np.abs(d["xbar1_h1"] + d["xbar1_h2"] - d["xbar1"]))),
        float(np.max(np.abs(d["xbar2_h1"] + d["xbar2_h2"] - d["xbar2"]))))
    err["resident_geographical_incidence_identity"] = float(np.max(np.abs(
        d["Inc_total"] - d["Inc_geo1"] - d["Inc_geo2"])))
    err["source_location_incidence_identity"] = max(
        float(np.max(np.abs(d["Inc_res1"] - d["Inc_h1_g1"] - d["Inc_h1_g2"]))),
        float(np.max(np.abs(d["Inc_res2"] - d["Inc_h2_g1"] - d["Inc_h2_g2"]))),
        float(np.max(np.abs(d["Inc_geo1"] - d["Inc_h1_g1"] - d["Inc_h2_g1"]))),
        float(np.max(np.abs(d["Inc_geo2"] - d["Inc_h1_g2"] - d["Inc_h2_g2"])))
    )
    err["mobility_derivative_decomposition"] = max(
        float(np.max(np.abs(d["dpi12"] - d["Mfat12"] - d["Mrisk12"]))),
        float(np.max(np.abs(d["dpi21"] - d["Mfat21"] - d["Mrisk21"])))
    )
    C = d["Cum"]
    err["cumulative_matrix_total_identity"] = abs(
        C["total"][-1] - (C["h1_g1"][-1] + C["h1_g2"][-1]
                           + C["h2_g1"][-1] + C["h2_g2"][-1]))
    state_ok = (
        np.min(Y[0:4, :]) >= -FEASIBILITY_TOL
        and np.max(Y[0:4, :]) <= 1.0 + FEASIBILITY_TOL
        and np.min(Y[4:6, :]) >= -FEASIBILITY_TOL
        and np.max(Y[4:6, :]) <= 1.0 + FEASIBILITY_TOL
        and np.min(d["pi12"]) >= -FEASIBILITY_TOL
        and np.max(d["pi12"]) <= p["q1"] + FEASIBILITY_TOL
        and np.min(d["pi21"]) >= -FEASIBILITY_TOL
        and np.max(d["pi21"]) <= p["q2"] + FEASIBILITY_TOL
    )
    return {"feasible": bool(state_ok), "identity_errors": err,
            "max_identity_error": max(err.values())}


# =============================================================================
# 8. Paired scan workers: every comparison uses identical initial conditions
# =============================================================================
def run_baseline_task(task):
    """Top-level worker for baseline trajectories (picklable on Windows)."""
    seed, model, p = task
    return integrate_trajectory(seed, model, p, N_BASE_POINTS, "equal_count",
                                ODE_RTOL, ODE_ATOL, ODE_MAX_STEP)


def run_pair_task(task):
    """Independent parameter point; integrate full and fatigue-free models as a pair."""
    (design, r_beta, c_alpha, c_alpha1, c_alpha2, seed,
     n_points, initial_mode) = task
    if design == "fixed_mean_2D":
        p = parameters_for_heterogeneity(r_beta, c_alpha)
    elif design == "R0_matched":
        p, _, _ = parameters_for_r0_matched(r_beta)
    elif design == "asymmetric_fatigue":
        p = parameters_for_asymmetric_fatigue(c_alpha1, c_alpha2)
        r_beta = p["beta1"] / p["beta2"]
    elif design == "initial_prevalence_matched":
        p = dict(BASE_PARAMS)
    else:
        raise ValueError(f"Unknown paired scan design: {design}")

    full = integrate_trajectory(seed, "full", p, n_points, initial_mode,
                                SCAN_RTOL, SCAN_ATOL, SCAN_MAX_STEP)
    free = integrate_trajectory(seed, "fatigue_free", p, n_points, initial_mode,
                                SCAN_RTOL, SCAN_ATOL, SCAN_MAX_STEP)
    row = pair_summary(full, free, design, r_beta, c_alpha, c_alpha1, c_alpha2)
    row["max_identity_error_full"] = validate_trajectory(full)["max_identity_error"]
    row["max_identity_error_fatigue_free"] = validate_trajectory(free)["max_identity_error"]
    return row


def run_tasks_parallel(tasks, worker, label):
    rows = []
    if not tasks:
        return rows
    if ENABLE_CPU_PARALLEL and MAX_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = [pool.submit(worker, task) for task in tasks]
            for i, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                if i % 25 == 0 or i == len(tasks):
                    log(f"  {label}: {i}/{len(tasks)} parameter points completed")
    else:
        for i, task in enumerate(tasks, start=1):
            rows.append(worker(task))
            if i % 25 == 0 or i == len(tasks):
                log(f"  {label}: {i}/{len(tasks)} parameter points completed")
    return rows


def run_baseline_pair_robustness(seed, standard_pair):
    """Re-integrate a baseline pair at tighter tolerances and a finer output grid."""
    p = dict(BASE_PARAMS)
    fine_full = integrate_trajectory(seed, "full", p, N_FINE_POINTS, "equal_count",
                                     FINE_RTOL, FINE_ATOL, FINE_MAX_STEP)
    fine_free = integrate_trajectory(seed, "fatigue_free", p, N_FINE_POINTS, "equal_count",
                                     FINE_RTOL, FINE_ATOL, FINE_MAX_STEP)
    standard_full = standard_pair["full"]
    standard_free = standard_pair["fatigue_free"]
    std_mf, std_m0 = cumulative_matrix(standard_full), cumulative_matrix(standard_free)
    fine_mf, fine_m0 = cumulative_matrix(fine_full), cumulative_matrix(fine_free)
    std_delta, fine_delta = std_mf - std_m0, fine_mf - fine_m0
    compare = {
        "C_full_geo1": (std_mf[:, 0].sum(), fine_mf[:, 0].sum()),
        "C_full_geo2": (std_mf[:, 1].sum(), fine_mf[:, 1].sum()),
        "C_free_geo1": (std_m0[:, 0].sum(), fine_m0[:, 0].sum()),
        "C_free_geo2": (std_m0[:, 1].sum(), fine_m0[:, 1].sum()),
        "delta_C_geo1": (std_delta[:, 0].sum(), fine_delta[:, 0].sum()),
        "delta_C_geo2": (std_delta[:, 1].sum(), fine_delta[:, 1].sum()),
        "delta_C_total": (std_delta.sum(), fine_delta.sum()),
    }
    rel_errors = {
        key: abs(a - b) / max(abs(b), 1.0)
        for key, (a, b) in compare.items()
    }
    std_peak_f, fine_peak_f = peak_bundle(standard_full), peak_bundle(fine_full)
    std_peak_0, fine_peak_0 = peak_bundle(standard_free), peak_bundle(fine_free)
    std_mob, fine_mob = mobility_metrics(standard_full), mobility_metrics(fine_full)
    peak_stable = all(
        std_peak_f[k]["second_peak_exists"] == fine_peak_f[k]["second_peak_exists"]
        and std_peak_0[k]["second_peak_exists"] == fine_peak_0[k]["second_peak_exists"]
        for k in ("global", "geo1", "geo2")
    )
    mobility_stable = std_mob["fatigue_driven_rebound"] == fine_mob["fatigue_driven_rebound"]
    return {
        "seed": seed,
        "max_relative_cumulative_metric_error": max(rel_errors.values()),
        "relative_errors": json.dumps(rel_errors, sort_keys=True),
        "peak_classification_stable": bool(peak_stable),
        "mobility_rebound_classification_stable": bool(mobility_stable),
        "standard_nfev_full": standard_full["nfev"],
        "fine_nfev_full": fine_full["nfev"],
        "standard_nfev_fatigue_free": standard_free["nfev"],
        "fine_nfev_fatigue_free": fine_free["nfev"],
    }


def run_scan_pair_robustness(design, seed):
    """按原扫描时间步长与更细积分比较代表性参数点。"""
    if design == "fixed_mean_extreme":
        p = parameters_for_heterogeneity(2.5, 2.0)
    elif design == "R0_matched_extreme":
        p, _, _ = parameters_for_r0_matched(2.5)
    elif design == "asymmetric_extreme":
        p = parameters_for_asymmetric_fatigue(2.0, 0.0)
    else:
        raise ValueError(f"Unknown robustness design: {design}")
    scan_full = integrate_trajectory(seed, "full", p, N_SCAN_POINTS, "equal_count",
                                     SCAN_RTOL, SCAN_ATOL, SCAN_MAX_STEP)
    scan_free = integrate_trajectory(seed, "fatigue_free", p, N_SCAN_POINTS, "equal_count",
                                     SCAN_RTOL, SCAN_ATOL, SCAN_MAX_STEP)
    fine_full = integrate_trajectory(seed, "full", p, N_FINE_POINTS, "equal_count",
                                     FINE_RTOL, FINE_ATOL, FINE_MAX_STEP)
    fine_free = integrate_trajectory(seed, "fatigue_free", p, N_FINE_POINTS, "equal_count",
                                     FINE_RTOL, FINE_ATOL, FINE_MAX_STEP)
    Ms_full, Ms_free = cumulative_matrix(scan_full), cumulative_matrix(scan_free)
    Mf_full, Mf_free = cumulative_matrix(fine_full), cumulative_matrix(fine_free)
    delta_scan, delta_fine = Ms_full - Ms_free, Mf_full - Mf_free
    full_err = np.max(np.abs(Ms_full - Mf_full) / np.maximum(np.abs(Mf_full), 1.0))
    free_err = np.max(np.abs(Ms_free - Mf_free) / np.maximum(np.abs(Mf_free), 1.0))
    delta_err = np.max(np.abs(delta_scan - delta_fine) / np.maximum(np.abs(delta_fine), 1.0))
    peak_scan, peak_fine = peak_bundle(scan_full), peak_bundle(fine_full)
    mob_scan, mob_fine = mobility_metrics(scan_full), mobility_metrics(fine_full)
    peak_stable = all(peak_scan[k]["second_peak_exists"] == peak_fine[k]["second_peak_exists"]
                      for k in ("global", "geo1", "geo2"))
    mob_stable = mob_scan["fatigue_driven_rebound"] == mob_fine["fatigue_driven_rebound"]
    return {
        "design": design, "seed": seed,
        "max_relative_full_C_matrix_error": float(full_err),
        "max_relative_fatigue_free_C_matrix_error": float(free_err),
        "max_relative_delta_C_matrix_error": float(delta_err),
        "peak_classification_stable": bool(peak_stable),
        "mobility_rebound_classification_stable": bool(mob_stable),
    }


def refined_scan_grid(reference, low, high, points):
    """保留原节点并去除浮点舍入形成的近重复值。"""
    additions = np.linspace(low, high, points)
    return np.unique(np.round(np.concatenate((reference, additions)), 12))


def aggregate_scan_rows(rows, group_keys, metric_keys):
    """Descriptive averages across the two deterministic seeding scenarios (not statistical estimates)."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        groups.setdefault(key, []).append(row)
    output = []
    for key, members in sorted(groups.items(), key=lambda item: item[0]):
        rec = {k: v for k, v in zip(group_keys, key)}
        rec["number_of_seeding_scenarios"] = len(members)
        for metric in metric_keys:
            vals = [float(m[metric]) for m in members if m.get(metric) is not None]
            rec[f"mean_{metric}"] = float(np.mean(vals)) if vals else None
        output.append(rec)
    return output


# =============================================================================
# 9. Baseline output and source-destination cumulative matrix
# =============================================================================
def baseline_summary_row(result):
    d, p = result["d"], result["parameters"]
    mob = mobility_metrics(result)
    peaks = peak_bundle(result)
    C = cumulative_matrix(result)
    rates = person_time_rates(result)
    return {
        "seed": result["seed"], "model": result["model"],
        "R0": compute_R0(p), "initial_mode": result["initial_mode"],
        "initial_x1": result["initial_state"][0], "initial_x2": result["initial_state"][1],
        "initial_infected_count": p["N1"] * result["initial_state"][0] + p["N2"] * result["initial_state"][1],
        "final_x1": d["x1"][-1], "final_x2": d["x2"][-1],
        "final_xbar1": d["xbar1"][-1], "final_xbar2": d["xbar2"][-1],
        "final_pi12": d["pi12"][-1], "final_pi21": d["pi21"][-1],
        "C_h1_g1": C[0, 0], "C_h1_g2": C[0, 1],
        "C_h2_g1": C[1, 0], "C_h2_g2": C[1, 1],
        "C_geo1": C[:, 0].sum(), "C_geo2": C[:, 1].sum(), "C_total": C.sum(),
        **rates, **mob,
        "global_second_peak": peaks["global"]["second_peak_exists"],
        "geo1_second_peak": peaks["geo1"]["second_peak_exists"],
        "geo2_second_peak": peaks["geo2"]["second_peak_exists"],
        "solver_nfev": result["nfev"],
    }


def baseline_source_matrix_rows(pair_by_seed):
    rows = []
    for seed, pair in pair_by_seed.items():
        Mf, M0 = cumulative_matrix(pair["full"]), cumulative_matrix(pair["fatigue_free"])
        for i, home in enumerate(("home_patch1", "home_patch2")):
            for j, geo in enumerate(("geographical_patch1", "geographical_patch2")):
                rows.append({"seed": seed, "home_origin": home, "infection_location": geo,
                             "C_full_fatigue": Mf[i, j], "C_fatigue_free": M0[i, j],
                             "delta_full_minus_free": Mf[i, j] - M0[i, j]})
        for j, geo in enumerate(("geographical_patch1", "geographical_patch2")):
            rows.append({"seed": seed, "home_origin": "ALL_HOME_ORIGINS",
                         "infection_location": geo,
                         "C_full_fatigue": Mf[:, j].sum(),
                         "C_fatigue_free": M0[:, j].sum(),
                         "delta_full_minus_free": (Mf - M0)[:, j].sum()})
        for i, home in enumerate(("home_patch1", "home_patch2")):
            rows.append({"seed": seed, "home_origin": home,
                         "infection_location": "ALL_GEOGRAPHICAL_LOCATIONS",
                         "C_full_fatigue": Mf[i, :].sum(),
                         "C_fatigue_free": M0[i, :].sum(),
                         "delta_full_minus_free": (Mf - M0)[i, :].sum()})
        rows.append({"seed": seed, "home_origin": "ALL_HOME_ORIGINS",
                     "infection_location": "ALL_GEOGRAPHICAL_LOCATIONS",
                     "C_full_fatigue": Mf.sum(), "C_fatigue_free": M0.sum(),
                     "delta_full_minus_free": (Mf - M0).sum()})
    return rows


def flatten_baseline(result):
    d, t, p = result["d"], result["t"], result["parameters"]
    rows = []
    for k in range(len(t)):
        rows.append({
            "seed": result["seed"], "model": result["model"], "time": float(t[k]),
            "x1": d["x1"][k], "x2": d["x2"][k],
            "xbar1": d["xbar1"][k], "xbar2": d["xbar2"][k],
            "P1": d["P1"][k], "P2": d["P2"][k], "F1": d["F1"][k], "F2": d["F2"][k],
            "pi12": d["pi12"][k], "pi21": d["pi21"][k],
            "dpi12": d["dpi12"][k], "dpi21": d["dpi21"][k],
            "Inc_total": d["Inc_total"][k], "Inc_geo1": d["Inc_geo1"][k],
            "Inc_geo2": d["Inc_geo2"][k],
            "Inc_h1_g1": d["Inc_h1_g1"][k], "Inc_h1_g2": d["Inc_h1_g2"][k],
            "Inc_h2_g1": d["Inc_h2_g1"][k], "Inc_h2_g2": d["Inc_h2_g2"][k],
            "Ngeo1": d["Ngeo1"][k], "Ngeo2": d["Ngeo2"][k],
            "Cum_h1_g1": d["Cum"]["h1_g1"][k], "Cum_h1_g2": d["Cum"]["h1_g2"][k],
            "Cum_h2_g1": d["Cum"]["h2_g1"][k], "Cum_h2_g2": d["Cum"]["h2_g2"][k],
            "Cum_geo1": d["Cum"]["geo1"][k], "Cum_geo2": d["Cum"]["geo2"][k],
            "Cum_person_time_geo1": d["Cum"]["Ngeo1"][k],
            "Cum_person_time_geo2": d["Cum"]["Ngeo2"][k],
            "Cum_susceptible_person_time_geo1": d["Cum"]["Sgeo1"][k],
            "Cum_susceptible_person_time_geo2": d["Cum"]["Sgeo2"][k],
            "R0": compute_R0(p),
        })
    return rows


# =============================================================================
# 10. Figures
# =============================================================================
HIGH = "#2878B5"
LOW = "#E1812C"
TOTAL = "#4D4D4D"


def color_on_white(color, opacity):
    """计算透明颜色覆盖白底时的等效不透明 RGB，供三种格式共用。"""
    return tuple(1.0 - opacity * (1.0 - channel) for channel in to_rgb(color))


def set_panel_title(ax, index, title):
    """面板序号使用从零开始的行优先索引，色标不参与编号。"""
    ax.set_title(f"({ascii_lowercase[index]}) {title}", loc="left", fontweight="bold")


def plot_baseline_figure(pair_by_seed, outdir):
    """Six-panel core figure: temporal differences + 2x2 source-location matrix."""
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 11.0), constrained_layout=True)
    t = pair_by_seed["high"]["full"]["t"]
    series = [
        ("Inc_total", "Change in total incidence", TOTAL),
        ("Inc_geo1", "Change in Patch 1 incidence", HIGH),
        ("Inc_geo2", "Change in Patch 2 incidence", LOW),
    ]
    for index, (ax, (key, title, color)) in enumerate(zip(axes.flat[:3], series)):
        vals = []
        for seed in ("high", "low"):
            f = pair_by_seed[seed]["full"]["d"]
            z = pair_by_seed[seed]["fatigue_free"]["d"]
            if key == "Inc_total":
                vals.append(f["Inc_total"] - z["Inc_total"])
            elif key == "Inc_geo1":
                vals.append(f["Inc_geo1"] - z["Inc_geo1"])
            else:
                vals.append(f["Inc_geo2"] - z["Inc_geo2"])
        mean = 0.5 * (vals[0] + vals[1])
        lo, hi = np.minimum(vals[0], vals[1]), np.maximum(vals[0], vals[1])
        ax.fill_between(t, lo, hi, color=color_on_white(color, 0.18), linewidth=0)
        ax.plot(t, mean, color=color, lw=1.8)
        ax.axhline(0, color="0.25", ls="--", lw=0.8)
        set_panel_title(ax, index, title)
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Event-rate difference (events/day)")
        ax.grid(color="0.94")

    ax = axes.flat[3]
    for seed, style in (("high", "-"), ("low", "--")):
        f = pair_by_seed[seed]["full"]["d"]
        z = pair_by_seed[seed]["fatigue_free"]["d"]
        ax.plot(t, f["pi12"] - z["pi12"], color=HIGH, ls=style, lw=1.5,
                label=rf"$\Delta\pi_{{12}}$, seed {SEED_PATCH[seed]}")
        ax.plot(t, f["pi21"] - z["pi21"], color=LOW, ls=style, lw=1.5,
                label=rf"$\Delta\pi_{{21}}$, seed {SEED_PATCH[seed]}")
    ax.axhline(0, color="0.25", ls="--", lw=0.8)
    set_panel_title(ax, 3, "Commuting fraction differences")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Change in commuting proportion")
    ax.legend(frameon=False, fontsize=8.0, ncol=2, loc="center right")
    ax.grid(color="0.94")

    ax = axes.flat[4]
    for geo, key, color in (("Patch 1", 0, HIGH), ("Patch 2", 1, LOW)):
        # Plot cumulative curves directly from stored trajectory arrays.
        dkey = "geo1" if key == 0 else "geo2"
        diffs = []
        for seed in ("high", "low"):
            Cf = pair_by_seed[seed]["full"]["d"]["Cum"][dkey]
            C0 = pair_by_seed[seed]["fatigue_free"]["d"]["Cum"][dkey]
            diffs.append(Cf - C0)
        m = 0.5 * (diffs[0] + diffs[1])
        ax.plot(t, m, color=color, lw=1.8, label=geo)
        ax.fill_between(t, np.minimum(diffs[0], diffs[1]),
                        np.maximum(diffs[0], diffs[1]), color=color_on_white(color, 0.15))
    ax.axhline(0, color="0.25", ls="--", lw=0.8)
    set_panel_title(ax, 4, "Cumulative geographical differences")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Change in cumulative infection events")
    ax.legend(frameon=False)
    ax.grid(color="0.94")

    # F 占据与 B、D 同宽的单元格。热图和色标均位于该单元格内。
    panel_f = axes.flat[5]
    panel_f.set_axis_off()
    set_panel_title(panel_f, 5, "Mean cumulative difference matrix")
    ax = panel_f.inset_axes([0.0, 0.0, 0.82, 1.0])
    colorbar_ax = panel_f.inset_axes([0.965, 0.0, 0.035, 1.0])
    matrices = []
    for seed in ("high", "low"):
        matrices.append(cumulative_matrix(pair_by_seed[seed]["full"])
                        - cumulative_matrix(pair_by_seed[seed]["fatigue_free"]))
    mat = 0.5 * (matrices[0] + matrices[1])
    vmax = max(float(np.max(np.abs(mat))), 1.0)
    # 用四个矢量色块绘制矩阵，避免 EPS 将大面积热图编码为位图。
    cell_edges = np.arange(3) - 0.5
    im = ax.pcolormesh(cell_edges, cell_edges, mat, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, shading="flat")
    ax.invert_yaxis()
    ax.set_xticks([0, 1], ["Patch 1", "Patch 2"])
    ax.set_yticks([0, 1], ["Patch 1", "Patch 2"])
    ax.set_xlabel("Infection location")
    ax.set_ylabel("Residence")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i,j]:+,.0f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(mat[i,j]) > 0.62 * vmax else "black")
    colorbar = fig.colorbar(im, cax=colorbar_ax, ticklocation="left")
    colorbar.ax.set_title("Events", fontsize=9.0, pad=5)
    fig.suptitle("Fatigue and the geographical distribution of infection events", fontsize=12)
    save_figure(fig, outdir / f"{EXPERIMENT_NAME}_baseline")


def plot_2d_heatmaps(rows, r_grid, c_grid, outdir, filename, title):
    """Two seed rows x three spatial burden outcomes."""
    metrics = [("delta_C_geo1", r"$\Delta C_{geo,1}$"),
               ("delta_C_geo2", r"$\Delta C_{geo,2}$"),
               ("delta_C_total", r"$\Delta C_{total}$")]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), constrained_layout=True)
    for i, seed in enumerate(("high", "low")):
        lookup = {(round(float(r["r_beta"]), 9), round(float(r["c_alpha"]), 9)): r for r in rows if r["seed"] == seed}
        for j, (metric, label) in enumerate(metrics):
            Z = np.zeros((len(c_grid), len(r_grid)))
            for iy, ca in enumerate(c_grid):
                for ix, rb in enumerate(r_grid):
                    Z[iy, ix] = lookup[(round(float(rb), 9), round(float(ca), 9))][metric]
            vmax = max(max(abs(float(row[metric])) for row in rows), 1.0)
            im = axes[i, j].pcolormesh(r_grid, c_grid, Z, shading="auto",
                                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            set_panel_title(axes[i, j], i * len(metrics) + j,
                            f"{SEED_PATCH[seed]} seeding: {label}")
            axes[i, j].set_xlabel(r"Transmission heterogeneity $r_\beta$")
            if j == 0:
                axes[i, j].set_ylabel(r"Common fatigue multiplier $c_\alpha$")
            fig.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.03)
    fig.suptitle(title, fontsize=11)
    save_figure(fig, outdir / filename)


def plot_r0_matched(rows, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    for index, (ax, seed) in enumerate(zip(axes, ("high", "low"))):
        sub = sorted([r for r in rows if r["seed"] == seed], key=lambda z: z["r_beta"])
        x = np.array([r["r_beta"] for r in sub])
        ax.plot(x, [r["delta_C_geo1"] for r in sub], "o-", color=HIGH, label=r"$\Delta C_{geo,1}$")
        ax.plot(x, [r["delta_C_geo2"] for r in sub], "s-", color=LOW, label=r"$\Delta C_{geo,2}$")
        ax.plot(x, [r["delta_C_total"] for r in sub], "^-", color=TOTAL, label=r"$\Delta C_{total}$")
        ax.axhline(0, color="0.25", ls="--", lw=0.8)
        set_panel_title(ax, index, f"{SEED_PATCH[seed]} seeding")
        ax.set_xlabel(r"Transmission heterogeneity $r_\beta$")
        ax.set_ylabel("Full fatigue minus fatigue-free (events)")
        ax.grid(color="0.94")
        ax.legend(frameon=False)
    fig.suptitle(r"Transmission heterogeneity at matched $\mathcal{R}_0$")
    save_figure(fig, outdir / f"{EXPERIMENT_NAME}_r0_matched")


def plot_asymmetric_fatigue(rows, c_grid, outdir):
    metrics = [("delta_C_geo1", r"$\Delta C_{geo,1}$"),
               ("delta_C_geo2", r"$\Delta C_{geo,2}$"),
               ("delta_C_total", r"$\Delta C_{total}$")]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), constrained_layout=True)
    for i, seed in enumerate(("high", "low")):
        lookup = {(round(float(r["c_alpha1"]), 8), round(float(r["c_alpha2"]), 8)): r
                  for r in rows if r["seed"] == seed}
        for j, (metric, label) in enumerate(metrics):
            Z = np.zeros((len(c_grid), len(c_grid)))
            for iy, ca2 in enumerate(c_grid):
                for ix, ca1 in enumerate(c_grid):
                    Z[iy, ix] = lookup[(round(float(ca1), 8), round(float(ca2), 8))][metric]
            vmax = max(max(abs(float(row[metric])) for row in rows), 1.0)
            im = axes[i, j].pcolormesh(c_grid, c_grid, Z, shading="auto",
                                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            set_panel_title(axes[i, j], i * len(metrics) + j,
                            f"{SEED_PATCH[seed]} seeding: {label}")
            axes[i, j].set_xlabel(r"$c_{\alpha_1}$")
            if j == 0:
                axes[i, j].set_ylabel(r"$c_{\alpha_2}$")
            fig.colorbar(im, ax=axes[i, j], fraction=0.046, pad=0.03)
    fig.suptitle("Asymmetric behavioral-fatigue accumulation", fontsize=11)
    save_figure(fig, outdir / f"{EXPERIMENT_NAME}_asymmetric_fatigue")


def plot_person_time_rate_figure(pair_by_seed, outdir):
    """Compare event counts, all-person-time rates, and susceptible-time hazards."""
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.0), constrained_layout=True)
    metrics = [
        ("delta_C_geo", "Cumulative event difference", "Events"),
        ("delta_rate_geo", "Total person-time rate", "Events per 1,000 person-days"),
        ("delta_rate_sus_geo", "Susceptible person-time rate", "Events per 1,000 susceptible person-days"),
    ]
    for i, seed in enumerate(("high", "low")):
        f, z = pair_by_seed[seed]["full"], pair_by_seed[seed]["fatigue_free"]
        Mf, M0 = cumulative_matrix(f), cumulative_matrix(z)
        rf, rz = person_time_rates(f), person_time_rates(z)
        values = [
            [float((Mf - M0)[:, 0].sum()), float((Mf - M0)[:, 1].sum())],
            [rf["rate_geo1_per_1000_person_days"] - rz["rate_geo1_per_1000_person_days"],
             rf["rate_geo2_per_1000_person_days"] - rz["rate_geo2_per_1000_person_days"]],
            [rf["rate_geo1_per_1000_susceptible_person_days"] - rz["rate_geo1_per_1000_susceptible_person_days"],
             rf["rate_geo2_per_1000_susceptible_person_days"] - rz["rate_geo2_per_1000_susceptible_person_days"]],
        ]
        for j, (key, title, unit) in enumerate(metrics):
            ax = axes[i, j]
            vals = values[j]
            bars = ax.bar(["Patch 1", "Patch 2"], vals,
                          color=[color_on_white(HIGH, 0.88), color_on_white(LOW, 0.88)])
            ax.axhline(0.0, color="0.2", ls="--", lw=0.8)
            set_panel_title(ax, i * len(metrics) + j, title)
            ax.set_ylabel(unit)
            # 将横向网格线画在柱体后面，避免遮挡柱体。
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.94")
            ax.margins(y=0.22)
            for bar, val in zip(bars, vals):
                offset = 3 if val >= 0 else -10
                ax.annotate(f"{val:+.2f}" if j > 0 else f"{val:+,.0f}",
                            (bar.get_x() + bar.get_width()/2, val),
                            xytext=(0, offset), textcoords="offset points",
                            ha="center", va="bottom" if val >= 0 else "top", fontsize=7)
        axes[i, 0].text(0.02, 0.97, f"{SEED_PATCH[seed]} seeding",
                        transform=axes[i, 0].transAxes, ha="left", va="top", fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none"})
    fig.suptitle("Infection-event counts versus person-time-standardized intensity", fontsize=11)
    save_figure(fig, outdir / f"{EXPERIMENT_NAME}_person_time")


# =============================================================================
# 11. Main workflow
# =============================================================================
def main():
    global LOG_HANDLE
    start = time.time()
    stamp = timestamp_now()
    script_dir = Path(__file__).resolve().parent
    root = Path(os.environ.get("EXPERIMENT_RESULT_ROOT", str(script_dir / "result")))
    outdir = root / "experiment5_spatial_epidemic_resurgence_v2" / f"run_{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = f"experiment5_v2_{stamp}"
    log_path = outdir / f"{prefix}_log.txt"
    summary_path = outdir / f"{prefix}_summary.json"
    validation_path = outdir / f"{prefix}_validation.txt"
    parameter_path = outdir / f"{prefix}_parameters.json"
    LOG_HANDLE = open(log_path, "w", encoding="utf-8")
    active_font = configure_plot_font()

    try:
        log("=" * 96)
        log("Experiment 5 v2: Spatial redistribution under behavioral fatigue")
        log(f"Timestamp: {stamp}; output={outdir}")
        log(f"Python={platform.python_version()}, NumPy={np.__version__}, SciPy={__import__('scipy').__version__}")
        log(f"CPU={os.cpu_count()}, parallel={ENABLE_CPU_PARALLEL}, workers={MAX_WORKERS}, quick={QUICK_TEST_MODE}")
        log(f"Plot font requested={PLOT_FONT_REQUESTED}, active={active_font}")
        validate_parameters(BASE_PARAMS)
        R0_base = compute_R0(BASE_PARAMS)
        log(f"Baseline R0={R0_base:.12f}; target R0={R0_TARGET:.12f}")
        if abs(R0_base - R0_TARGET) > 2.0e-10:
            raise RuntimeError("R0_TARGET does not match the baseline R0 from the current model code.")

        # ---------------- Stage 1: baseline 6 trajectories ----------------
        log("[1/8] Baseline trajectories: 2 seeding locations x 3 model structures")
        baseline_tasks = [(seed, model) for seed in ("high", "low")
                          for model in ("full", "fatigue_free", "no_response")]
        baseline_results = {}
        tasks = [(seed, model, dict(BASE_PARAMS)) for seed, model in baseline_tasks]
        baseline_list = run_tasks_parallel(tasks, run_baseline_task, "Baseline")
        # Map results after parallel execution
        for r in baseline_list:
            baseline_results[(r["seed"], r["model"])] = r

        baseline_summary = [baseline_summary_row(r) for r in baseline_list]
        write_csv(outdir / f"{prefix}_baseline_summary.csv", baseline_summary)
        baseline_ts = []
        for r in baseline_list:
            baseline_ts.extend(flatten_baseline(r))
        write_csv(outdir / f"{prefix}_baseline_timeseries.csv", baseline_ts)

        pair_by_seed = {}
        for seed in ("high", "low"):
            pair_by_seed[seed] = {
                "full": baseline_results[(seed, "full")],
                "fatigue_free": baseline_results[(seed, "fatigue_free")],
            }
        baseline_pair_rows = [pair_summary(pair_by_seed[s]["full"], pair_by_seed[s]["fatigue_free"],
                                           "baseline_equal_count", r_beta=1.4, c_alpha=1.0)
                              for s in ("high", "low")]
        write_csv(outdir / f"{prefix}_baseline_paired_contrast.csv", baseline_pair_rows)
        late_rows = [
            row for pair in pair_by_seed.values()
            for row in late_accumulation_rows(pair["full"], pair["fatigue_free"])
        ]
        write_csv(outdir / f"{prefix}_baseline_late_accumulation.csv", late_rows)
        source_rows = baseline_source_matrix_rows(pair_by_seed)
        write_csv(outdir / f"{prefix}_baseline_source_destination_matrix.csv", source_rows)

        # ---------------- Stage 2: fixed arithmetic-mean paired 2D scan ----------------
        log("[2/8] Fixed-arithmetic-mean paired 2D scan")
        if QUICK_TEST_MODE:
            r_grid_2d = np.array([1.0, 1.4, 2.0, 2.5])
            c_grid = np.array([0.0, 1.0, 2.0])
            n_scan = 301
        elif REFERENCE_GRID:
            r_grid_2d = R_GRID_2D_PRODUCTION.copy()
            c_grid = C_GRID_PRODUCTION.copy()
            n_scan = N_SCAN_POINTS
        else:
            r_grid_2d = refined_scan_grid(R_GRID_2D_PRODUCTION, R_BETA_MIN,
                                          R_BETA_MAX, N_FIXED_MEAN_RATIO_POINTS)
            c_grid = refined_scan_grid(C_GRID_PRODUCTION, C_ALPHA_MIN,
                                      C_ALPHA_MAX, N_FIXED_MEAN_FATIGUE_POINTS)
            n_scan = N_DENSE_SCAN_POINTS
        tasks_2d = [("fixed_mean_2D", float(rb), float(ca), None, None, seed,
                     n_scan, "equal_count")
                    for rb in r_grid_2d for ca in c_grid for seed in ("high", "low")]
        scan_rows = run_tasks_parallel(tasks_2d, run_pair_task, "Fixed-mean paired scan")
        scan_rows.sort(key=lambda r: (r["seed"], r["r_beta"], r["c_alpha"]))
        write_csv(outdir / f"{prefix}_fixed_mean_heterogeneity_paired_scan.csv", scan_rows)
        fixed_mean_avg_rows = aggregate_scan_rows(
            scan_rows, ["r_beta", "c_alpha"],
            ["delta_C_geo1", "delta_C_geo2", "delta_C_total",
             "delta_C_geo1_pct", "delta_C_geo2_pct", "delta_C_total_pct"])
        write_csv(outdir / f"{prefix}_fixed_mean_scan_seed_average.csv", fixed_mean_avg_rows)

        # ---------------- Stage 3: R0-matched paired scan ----------------
        log("[3/8] R0-matched paired heterogeneity scan")
        if QUICK_TEST_MODE:
            r_grid_r0 = np.array([1.0, 1.4, 2.0, 2.5])
        elif REFERENCE_GRID:
            r_grid_r0 = R_GRID_R0_PRODUCTION.copy()
        else:
            r_grid_r0 = refined_scan_grid(R_GRID_R0_PRODUCTION, R_BETA_MIN,
                                          R_BETA_MAX, N_R0_MATCHED_RATIO_POINTS)
        tasks_r0 = [("R0_matched", float(rb), None, None, None, seed,
                     n_scan, "equal_count")
                    for rb in r_grid_r0 for seed in ("high", "low")]
        r0_rows = run_tasks_parallel(tasks_r0, run_pair_task, "R0-matched scan")
        # Add the beta scaling factor and the unadjusted R0 for transparent auditing.
        for row in r0_rows:
            _, raw_R0, mult = parameters_for_r0_matched(row["r_beta"])
            row["R0_unmatched"] = raw_R0
            row["common_beta_multiplier"] = mult
            row["R0_match_error"] = row["R0"] - R0_TARGET
        r0_rows.sort(key=lambda r: (r["seed"], r["r_beta"]))
        write_csv(outdir / f"{prefix}_R0_matched_paired_scan.csv", r0_rows)
        r0_avg_rows = aggregate_scan_rows(
            r0_rows, ["r_beta"],
            ["delta_C_geo1", "delta_C_geo2", "delta_C_total",
             "delta_C_geo1_pct", "delta_C_geo2_pct", "delta_C_total_pct"])
        write_csv(outdir / f"{prefix}_R0_matched_seed_average.csv", r0_avg_rows)

        # ---------------- Stage 4: asymmetric fatigue scan ----------------
        log("[4/8] Asymmetric fatigue accumulation scan")
        if QUICK_TEST_MODE:
            c_asym = np.array([0.0, 1.0, 2.0])
        elif REFERENCE_GRID:
            c_asym = C_ALPHA_ASYM_PRODUCTION.copy()
        else:
            c_asym = refined_scan_grid(C_ALPHA_ASYM_PRODUCTION, C_ALPHA_MIN,
                                       C_ALPHA_MAX, N_ASYMMETRIC_FATIGUE_POINTS)
        tasks_asym = [("asymmetric_fatigue", 1.4, None, float(c1), float(c2), seed,
                       n_scan, "equal_count")
                      for c1 in c_asym for c2 in c_asym for seed in ("high", "low")]
        asym_rows = run_tasks_parallel(tasks_asym, run_pair_task, "Asymmetric-fatigue scan")
        asym_rows.sort(key=lambda r: (r["seed"], r["c_alpha1"], r["c_alpha2"]))
        write_csv(outdir / f"{prefix}_asymmetric_fatigue_paired_scan.csv", asym_rows)
        asym_avg_rows = aggregate_scan_rows(
            asym_rows, ["c_alpha1", "c_alpha2"],
            ["delta_C_geo1", "delta_C_geo2", "delta_C_total",
             "delta_C_geo1_pct", "delta_C_geo2_pct", "delta_C_total_pct"])
        write_csv(outdir / f"{prefix}_asymmetric_fatigue_seed_average.csv", asym_avg_rows)

        # ---------------- Stage 5: equal initial-prevalence robustness ----------------
        log("[5/8] Equal initial prevalence robustness: same 0.5% prevalence in seeded patch")
        tasks_prev = [("initial_prevalence_matched", 1.4, 1.0, None, None, seed,
                       N_BASE_POINTS, "equal_prevalence") for seed in ("high", "low")]
        prevalence_rows = run_tasks_parallel(tasks_prev, run_pair_task, "Equal-prevalence robustness")
        prevalence_rows.sort(key=lambda r: r["seed"])
        write_csv(outdir / f"{prefix}_equal_initial_prevalence_robustness.csv", prevalence_rows)

        # ---------------- Stage 6: numerical robustness and peak threshold sensitivity ----------------
        log("[6/8] Numerical robustness and peak-detection threshold sensitivity")
        robustness_rows = [
            run_baseline_pair_robustness(seed, pair_by_seed[seed])
            for seed in ("high", "low")
        ]
        scan_resolution_rows = [
            run_scan_pair_robustness("fixed_mean_extreme", "high"),
            run_scan_pair_robustness("R0_matched_extreme", "low"),
            run_scan_pair_robustness("asymmetric_extreme", "high"),
        ]
        write_csv(outdir / f"{prefix}_numerical_robustness_checks.csv", robustness_rows)
        write_csv(outdir / f"{prefix}_scan_resolution_robustness.csv", scan_resolution_rows)
        peak_rows = []
        for r in baseline_list:
            for threshold in PEAK_PROMINENCE_THRESHOLDS:
                peaks = {
                    "global": detect_second_peak(r["t"], r["d"]["Inc_total"], threshold),
                    "geo1": detect_second_peak(r["t"], r["d"]["Inc_geo1"], threshold),
                    "geo2": detect_second_peak(r["t"], r["d"]["Inc_geo2"], threshold),
                }
                for metric, rec in peaks.items():
                    peak_rows.append({"seed": r["seed"], "model": r["model"],
                                      "threshold": threshold, "metric": metric, **rec})
        write_csv(outdir / f"{prefix}_baseline_peak_sensitivity.csv", peak_rows)

        # Main paired scan validation and special exact checks.
        checks = []
        def add_check(name, ok, detail):
            checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})

        base_checks = [validate_trajectory(r) for r in baseline_list]
        add_check("Baseline R0 reproduces the previously established value",
                  abs(R0_base - R0_TARGET) <= 2.0e-10, f"R0={R0_base:.12f}")
        add_check("All six baseline trajectories are feasible",
                  all(v["feasible"] for v in base_checks), f"n={len(base_checks)}")
        max_base_identity = max(v["max_identity_error"] for v in base_checks)
        add_check("Baseline incidence/source-location identities",
                  max_base_identity <= IDENTITY_TOL, f"max error={max_base_identity:.3e}")
        robustness_ok = all(
            r["max_relative_cumulative_metric_error"] <= NUMERICAL_ROBUSTNESS_TOL
            and r["peak_classification_stable"]
            and r["mobility_rebound_classification_stable"]
            for r in robustness_rows
        )
        add_check("Paired spatial-burden and event classifications are stable under tighter integration",
                  robustness_ok,
                  f"max relative error={max(r['max_relative_cumulative_metric_error'] for r in robustness_rows):.3e}; cases={len(robustness_rows)}")
        scan_resolution_ok = all(
            max(r["max_relative_full_C_matrix_error"],
                r["max_relative_fatigue_free_C_matrix_error"],
                r["max_relative_delta_C_matrix_error"]) <= NUMERICAL_ROBUSTNESS_TOL
            and r["peak_classification_stable"]
            and r["mobility_rebound_classification_stable"]
            for r in scan_resolution_rows
        )
        add_check("Representative parameter-scan results are stable against fine-grid integration",
                  scan_resolution_ok,
                  f"max relative error={max(max(r['max_relative_full_C_matrix_error'], r['max_relative_fatigue_free_C_matrix_error'], r['max_relative_delta_C_matrix_error']) for r in scan_resolution_rows):.3e}; cases={len(scan_resolution_rows)}")
        # In c_alpha=0, full and fatigue-free equations must coincide.
        zero_alpha_rows = [r for r in scan_rows if abs(r["c_alpha"]) < 1.0e-12]
        zero_alpha_error = max((abs(r["delta_C_total"]) for r in zero_alpha_rows), default=float("inf"))
        add_check("c_alpha=0 makes full and fatigue-free models coincide",
                  zero_alpha_error <= 1.0e-7, f"max |delta C_total|={zero_alpha_error:.3e}")
        # Fixed-mean scan audit.
        mean_error = max((abs(0.5 * (r["beta1"] + r["beta2"]) - BETA_ARITHMETIC_MEAN)
                          for r in scan_rows), default=float("inf"))
        add_check("Fixed-mean scan preserves arithmetic mean beta",
                  mean_error <= 1.0e-12, f"max mean error={mean_error:.3e}")
        # R0 matching and heterogeneity ratio audit.
        r0_error = max((abs(r["R0"] - R0_TARGET) for r in r0_rows), default=float("inf"))
        ratio_error = max((abs(r["beta1"] / r["beta2"] - r["r_beta"]) for r in r0_rows), default=float("inf"))
        add_check("R0-matched scan fixes R0 at the baseline value",
                  r0_error <= 2.0e-8, f"max R0 mismatch={r0_error:.3e}")
        add_check("R0 matching preserves r_beta",
                  ratio_error <= 2.0e-10, f"max ratio mismatch={ratio_error:.3e}")
        # Asymmetric scan has the correct alpha parameterization.
        asym_ok = all(abs(r["alpha1"] - BASE_PARAMS["alpha1"] * r["c_alpha1"]) < 1.0e-12
                      and abs(r["alpha2"] - BASE_PARAMS["alpha2"] * r["c_alpha2"]) < 1.0e-12
                      for r in asym_rows)
        add_check("Asymmetric scan independently scales alpha1 and alpha2", asym_ok,
                  f"rows={len(asym_rows)}")
        # Equal prevalence test: initial infection fraction in seeded patch is identical.
        prev_ok = all(abs((r["initial_x1"] if r["seed"] == "high" else r["initial_x2"])
                          - INITIAL_PATCH_PREVALENCE) < 1.0e-12 for r in prevalence_rows)
        add_check("Initial-prevalence robustness uses the same 0.5% seed prevalence",
                  prev_ok, f"rows={len(prevalence_rows)}")
        all_scan_feasible = all(r["feasible_full"] and r["feasible_fatigue_free"]
                                for r in scan_rows + r0_rows + asym_rows + prevalence_rows)
        add_check("All paired scan trajectories remain feasible", all_scan_feasible,
                  f"paired parameter points={len(scan_rows)+len(r0_rows)+len(asym_rows)+len(prevalence_rows)}")
        all_finite = all(np.all(np.isfinite([r["delta_C_geo1"], r["delta_C_geo2"], r["delta_C_total"]]))
                         for r in scan_rows + r0_rows + asym_rows + prevalence_rows)
        add_check("All paired cumulative-burden contrasts are finite", all_finite,
                  f"rows={len(scan_rows)+len(r0_rows)+len(asym_rows)+len(prevalence_rows)}")
        positive_person_time = all(
            r["person_time_full_geo1"] > 0 and r["person_time_full_geo2"] > 0
            and r["susceptible_person_time_full_geo1"] > 0
            and r["susceptible_person_time_full_geo2"] > 0
            for r in scan_rows + r0_rows + asym_rows + prevalence_rows
        )
        add_check("Geographical and susceptible person-time denominators are positive",
                  positive_person_time, "All paired model comparisons")
        # The 2x2 source matrix must sum to the geographical totals for baseline contrasts.
        source_identity_error = 0.0
        for seed in ("high", "low"):
            mat = (cumulative_matrix(pair_by_seed[seed]["full"])
                   - cumulative_matrix(pair_by_seed[seed]["fatigue_free"]))
            source_identity_error = max(source_identity_error,
                                        abs(mat.sum() - baseline_pair_rows[0 if seed == "high" else 1]["delta_C_total"]))
        add_check("2x2 source-location matrix closes to the total infection-event difference",
                  source_identity_error <= 1.0e-7, f"error={source_identity_error:.3e}")
        passed = sum(c["passed"] for c in checks)
        write_csv(outdir / f"{prefix}_validation_checks.csv", checks)

        # ---------------- Stage 7: figures ----------------
        log("[7/8] Generating publication-quality figures")
        log("  Figure 5: baseline temporal and source-location decomposition")
        plot_baseline_figure(pair_by_seed, outdir)
        log("  Figure 6: fixed-mean heterogeneity heatmaps")
        plot_2d_heatmaps(scan_rows, r_grid_2d, c_grid, outdir,
                         f"{EXPERIMENT_NAME}_fixed_mean",
                         "Spatial infection-event differences across transmission heterogeneity and fatigue")
        log("  Figure S1: R0-matched heterogeneity scan")
        plot_r0_matched(r0_rows, outdir)
        log("  Figure S2: asymmetric-fatigue scan")
        plot_asymmetric_fatigue(asym_rows, c_asym, outdir)
        log("  Figure S3: counts and person-time-standardized rates")
        plot_person_time_rate_figure(pair_by_seed, outdir)

        # ---------------- Stage 8: summary and reports ----------------
        log("[8/8] Writing consolidated summary and validation report")
        parameter_record = {
            "experiment": "Experiment 5 second-round spatial redistribution analysis",
            "baseline_parameters": BASE_PARAMS,
            "R0_target": R0_TARGET,
            "time_interval": [T_START, T_END],
            "initial_conditions": {
                "equal_count_mode": {"total_initial_infections": INITIAL_INFECTED_COUNT,
                                      "high_patch_prevalence": INITIAL_INFECTED_COUNT / BASE_PARAMS["N1"],
                                      "low_patch_prevalence": INITIAL_INFECTED_COUNT / BASE_PARAMS["N2"]},
                "equal_prevalence_mode": {"seed_patch_prevalence": INITIAL_PATCH_PREVALENCE,
                                          "high_patch_initial_count": INITIAL_PATCH_PREVALENCE * BASE_PARAMS["N1"],
                                          "low_patch_initial_count": INITIAL_PATCH_PREVALENCE * BASE_PARAMS["N2"]},
            },
            "fixed_mean_scan": {"r_beta_grid": r_grid_2d, "c_alpha_grid": c_grid,
                                "arithmetic_mean_beta": BETA_ARITHMETIC_MEAN,
                                "paired_full_vs_fatigue_free": True},
            "R0_matched_scan": {"r_beta_grid": r_grid_r0, "target_R0": R0_TARGET,
                                "paired_full_vs_fatigue_free": True},
            "asymmetric_fatigue_scan": {"c_alpha1_grid": c_asym, "c_alpha2_grid": c_asym,
                                        "alpha1_definition": "alpha1_base*c_alpha1",
                                        "alpha2_definition": "alpha2_base*c_alpha2"},
            "ODE": {"method": ODE_METHOD, "base_points": N_BASE_POINTS,
                    "scan_points": n_scan, "rtol": ODE_RTOL, "atol": ODE_ATOL,
                    "max_step": ODE_MAX_STEP, "scan_rtol": SCAN_RTOL,
                    "scan_atol": SCAN_ATOL, "scan_max_step": SCAN_MAX_STEP},
            "parallel": {"enabled": ENABLE_CPU_PARALLEL, "workers": MAX_WORKERS,
                         "quick_test_mode": QUICK_TEST_MODE},
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": __import__("scipy").__version__,
                         "matplotlib": matplotlib.__version__, "plot_font": active_font},
        }
        with open(parameter_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(parameter_record), f, ensure_ascii=False, indent=2)

        summary = {
            "experiment": parameter_record["experiment"],
            "timestamp": stamp, "baseline_R0": R0_base,
            "baseline_summary": baseline_summary,
            "baseline_paired_contrasts": baseline_pair_rows,
            "baseline_source_destination_matrix": source_rows,
            "fixed_mean_scan": {
                "rows": len(scan_rows),
                "fatigue_rebound_count": {s: sum(bool(r["fatigue_driven_rebound"]) for r in scan_rows if r["seed"] == s)
                                           for s in ("high", "low")},
                "full_global_second_peak_count": {s: sum(bool(r["full_global_second_peak"]) for r in scan_rows if r["seed"] == s)
                                                   for s in ("high", "low")},
                "spatial_redistribution_sign_counts": {
                    s: {"high_geo_decrease_low_geo_increase": sum(
                        r["delta_C_geo1"] < 0 and r["delta_C_geo2"] > 0
                        for r in scan_rows if r["seed"] == s)} for s in ("high", "low")},
            },
            "peak_sensitivity_counts_2D_full_fatigue": {
                seed: {
                    f"{metric}_{threshold}": sum(
                        bool(r[f"full_{metric}_second_peak_{threshold}"])
                        for r in scan_rows if r["seed"] == seed
                    )
                    for metric in ("global", "geo1", "geo2")
                    for threshold in ("2pct", "5pct", "10pct")
                }
                for seed in ("high", "low")
            },
            "R0_matched_scan": {
                "rows": len(r0_rows), "target_R0": R0_TARGET,
                "max_abs_R0_error": r0_error,
                "delta_C_geo1_range": [min(r["delta_C_geo1"] for r in r0_rows), max(r["delta_C_geo1"] for r in r0_rows)],
                "delta_C_geo2_range": [min(r["delta_C_geo2"] for r in r0_rows), max(r["delta_C_geo2"] for r in r0_rows)],
                "delta_C_total_range": [min(r["delta_C_total"] for r in r0_rows), max(r["delta_C_total"] for r in r0_rows)],
                "seed_averaged_rows": r0_avg_rows,
            },
            "asymmetric_fatigue_scan": {
                "rows": len(asym_rows),
                "high_geo_decrease_low_geo_increase_count": {
                    s: sum(r["delta_C_geo1"] < 0 and r["delta_C_geo2"] > 0 for r in asym_rows if r["seed"] == s)
                    for s in ("high", "low")},
                "reverse_direction_count": {
                    s: sum(r["delta_C_geo1"] > 0 and r["delta_C_geo2"] < 0 for r in asym_rows if r["seed"] == s)
                    for s in ("high", "low")},
                "seed_averaged_rows": asym_avg_rows,
            },
            "equal_initial_prevalence_robustness": prevalence_rows,
            "numerical_robustness_checks": robustness_rows,
            "scan_resolution_robustness_checks": scan_resolution_rows,
            "peak_detection_thresholds": PEAK_PROMINENCE_THRESHOLDS,
            "validation_checks": checks, "checks_passed": passed, "checks_total": len(checks),
            "interpretation_notes": [
                "Delta is always full fatigue minus fatigue-free adaptive mobility.",
                "Rows of the 2x2 cumulative matrix identify home-resident origin; columns identify geographical infection location.",
                "Cumulative SIS incidence counts infection events and can count repeated infections of the same person.",
                "Geographical incidence rates are standardized by integrated geographical person-time and susceptible person-time.",
                "The second-peak detector is an operational numerical criterion, not a mathematical theorem.",
                "The fixed-arithmetic-mean and R0-matched scans answer different questions and should both be reported.",
            ],
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

        report = [
            "Experiment 5 v2 Validation Report", "=" * 92,
            f"Timestamp: {stamp}", f"Automatic checks: {passed}/{len(checks)}", "",
            *[f"{'PASS' if c['passed'] else 'FAIL'} | {c['check']} | {c['detail']}" for c in checks],
            "", f"Fixed-mean paired scan rows: {len(scan_rows)}",
            f"R0-matched paired scan rows: {len(r0_rows)}",
            f"Asymmetric-fatigue paired scan rows: {len(asym_rows)}",
            f"Equal-prevalence robustness rows: {len(prevalence_rows)}",
            f"Fine-tolerance baseline robustness cases: {len(robustness_rows)}",
            f"Fine-grid parameter-scan robustness cases: {len(scan_resolution_rows)}",
            f"R0 target: {R0_TARGET:.12f}; maximum mismatch: {r0_error:.3e}",
            "", "Interpretation guardrails:",
            "- Negative delta_C_geo1 and positive delta_C_geo2 indicate a shift in cumulative geographical infection events toward patch 2 relative to the fatigue-free adaptive comparator.",
            "- Such a spatial shift is not, by itself, evidence of a second epidemic wave.",
            "- The 2x2 matrix rows are resident origins and columns are geographical infection locations.",
            "- The two initial seeding locations in the equal-count baseline have different local initial prevalences; the equal-prevalence analysis is reported separately.",
            "- R0 matching controls the disease-free invasion potential while preserving the prescribed beta1/beta2 ratio.",
            "- All cumulative SIS quantities are infection events, not cumulative unique infected individuals.",
            "- Compare event counts with person-time and susceptible-person-time standardized rates: a larger event count need not imply a larger per-capita transmission intensity.",
        ]
        validation_path.write_text("\n".join(report), encoding="utf-8")

        elapsed = time.time() - start
        log(f"Completed in {elapsed:.1f} seconds; automatic checks={passed}/{len(checks)}")
        log(f"Output directory: {outdir}")
        log(f"Summary: {summary_path}")
        log(f"Validation: {validation_path}")
        log(f"Figures: {EXPERIMENT_NAME}_*.pdf, *.png, *.eps")
        if passed != len(checks):
            log("WARNING: At least one validation check failed. Inspect the report before using results in the manuscript.")
        else:
            log("All automatic validation checks passed.")
        log("=" * 96)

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
