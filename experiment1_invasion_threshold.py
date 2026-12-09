# -*- coding: utf-8 -*-
"""
实验一：基本再生数与疾病入侵阈值
Experiment 1: Basic Reproduction Number and Epidemic Invasion Threshold

实验目的：
1. 按论文第3.2节式(24)-(34)构造DFE基准通勤矩阵、有效感染率映射矩阵B、
   新感染矩阵A及下一代矩阵K=A D_gamma^{-1}，计算R0=rho(K)。
2. 扫描共同传播率倍数 c_beta，验证 R0(c_beta)=c_beta*R0(1)。
3. 按论文第3.3节式(42)-(45)构造完整六维DFE Jacobian，验证其谱横坐标
   与R0-1的符号关系，以及R0=1时一个简单零特征值的阈值结构。
4. 改变行为参数，验证它们不改变R0和感染子系统的线性入侵阈值。
5. 对R0<1和R0>1两种情景进行完整六维ODE早期感染轨迹模拟。

注意：
- 本实验验证疾病入侵阈值，不用于证明地方病平衡点存在、唯一或全局稳定。
- R0=1时DFE非双曲，线性化不能单独决定非线性局部稳定性；本程序不对临界情景
  作非线性稳定性判断。
- 2x2和6x6矩阵规模很小，使用NumPy稠密矩阵比稀疏矩阵更合适。
- 所有数据先在内存中汇总，完成计算后批量写盘；本实验数据量较小，不需要硬盘分段缓存。

运行环境：Python 3.10+；numpy、scipy、matplotlib
安装命令：pip install numpy scipy matplotlib
"""

# =============================================================================
# 0. 用户参数区（所有可调整参数集中在本文件最前面）
# =============================================================================

# ---------- CPU并行设置 ----------
PARALLEL_ENABLED = True          # 是否开启CPU并行；Windows请保留主程序保护
MAX_WORKERS = 8                  # 14700KF可先使用8个进程；可按实际负载调整
PARALLEL_CHUNKSIZE = 4           # ProcessPoolExecutor任务分块
PROGRESS_PRINT_EVERY = 10        # 控制台每完成多少个小任务输出一次进度

# ---------- 输出与绘图设置 ----------
RESULT_ROOT_NAME = "result"     # 结果根目录，位于本脚本所在目录
EXPERIMENT_FOLDER = "experiment1_invasion_threshold"  # 固定文件夹名，不带时间戳
FIGURE_SIZE = (7.2, 4.8)         # 单图/多子图统一尺寸
FIGURE_DPI = 600
FONT_NAME = "Times New Roman"
SAVE_PNG = True
SAVE_EPS = True
SAVE_PDF = True

# ---------- 基准流行病学参数 ----------
N_BASE = (12000.0, 8000.0)       # 两个居民斑块人口 N1,N2
BETA_BASE = (0.42, 0.30)         # 两个地理斑块传播率 beta1,beta2
GAMMA_BASE = (0.15, 0.13)        # 两个居民斑块恢复率 gamma1,gamma2
Q_BASE = (0.18, 0.12)            # DFE基准通勤比例 q1,q2

# ---------- 行为参数（仅用于验证其不改变R0） ----------
SIGMA_BASE = (0.35, 0.28)        # 风险感知调整速度
ALPHA_BASE = (0.20, 0.25)        # 疲劳累积率
DELTA_BASE = (0.10, 0.12)        # 疲劳恢复率
ETA_BASE = (0.85, 0.75)          # 风险规避强度
OMEGA_BASE = 0.65                # 路线风险权重
KP_BASE = 0.25                   # 风险感知饱和参数

# ---------- 主传播率倍数扫描 ----------
BETA_MULT_MIN = 0.10
BETA_MULT_MAX = 1.60
BETA_MULT_COUNT = 601            # 包含端点
THRESHOLD_CLASS_TOL = 1.0e-9     # R0=1分类容差
EIGENVALUE_ZERO_TOL = 1.0e-8     # 临界零特征值判定容差
SCALING_CHECK_TOL = 1.0e-11

# ---------- 早期入侵ODE情景 ----------
SUBCRITICAL_R0_TARGET = 0.75     # R0<1情景的目标R0
SUPERCRITICAL_R0_TARGET = 1.25   # R0>1情景的目标R0
ODE_T_END = 160.0
ODE_OUTPUT_POINTS = 1601
ODE_RTOL = 1.0e-9
ODE_ATOL = 1.0e-14
INITIAL_X = (1.0e-5, 0.8e-5)    # 小的正感染扰动；不能取全零，否则始终停留在DFE
INITIAL_P = (0.0, 0.0)
INITIAL_F = (0.0, 0.0)
GROWTH_FIT_T_MIN = 10.0
GROWTH_FIT_T_MAX = 100.0

# ---------- 行为参数不变性随机检验 ----------
BEHAVIOR_RANDOM_CASES = 100
RANDOM_SEED = 20261203
ALPHA_RANDOM_RANGE = (0.02, 0.90)
DELTA_RANDOM_RANGE = (0.02, 0.50)
ETA_RANDOM_RANGE = (0.10, 1.00)
SIGMA_RANDOM_RANGE = (0.05, 1.20)
OMEGA_RANDOM_RANGE = (0.05, 0.95)
KP_RANDOM_RANGE = (0.05, 1.00)

# ---------- 辅助参数扫描（按计划表：beta2/beta1、N1/N2、q1、q2） ----------
AUX_SCAN_POINTS = 241
BETA_RATIO_RANGE = (0.25, 1.50)   # beta2/beta1；beta1固定，beta2随比例变化
POP_RATIO_RANGE = (0.50, 2.50)    # N1/N2；总人口N1+N2保持不变
Q1_RANGE = (0.05, 0.35)          # q1扫描，q2保持基准值
Q2_RANGE = (0.05, 0.35)          # q2扫描，q1保持基准值

# ---------- 数值验证容差 ----------
MATRIX_ROW_SUM_TOL = 1.0e-12
JACOBIAN_FD_STEP = 1.0e-7
JACOBIAN_FD_TOL = 2.0e-6
ODE_DIRECTION_TOL = 1.0e-10

# =============================================================================
# 1. 导入库及全局绘图配置
# =============================================================================

import os
import sys
import csv
import json
import time
import math
import gc
import platform
import traceback
import multiprocessing as mp
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib import font_manager

# 优先使用Times New Roman；若当前系统没有安装，则一次性回退到衬线字体，避免反复警告。
try:
    font_manager.findfont(FONT_NAME, fallback_to_default=False)
    ACTUAL_FONT_NAME = FONT_NAME
except Exception:
    ACTUAL_FONT_NAME = "DejaVu Serif"
    print(f"[FONT NOTICE] {FONT_NAME} is unavailable on this computer; using {ACTUAL_FONT_NAME}. "
          "On Windows with Times New Roman installed, the requested font will be used.", flush=True)

plt.rcParams["font.family"] = ACTUAL_FONT_NAME
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8
plt.rcParams["axes.titlesize"] = 9
plt.rcParams["axes.labelsize"] = 8
plt.rcParams["legend.fontsize"] = 6.5
plt.rcParams["xtick.labelsize"] = 7
plt.rcParams["ytick.labelsize"] = 7
plt.rcParams["savefig.dpi"] = FIGURE_DPI


# =============================================================================
# 2. 通用工具：时间戳、进度、文件写入、JSON序列化
# =============================================================================

def make_unique_timestamp(folder: Path, script_name: str) -> str:
    """生成微秒级时间戳；如仍冲突则等待后重试，避免覆盖旧文件。"""
    while True:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        expected = list(folder.glob(f"*_{stamp}.*"))
        if not expected:
            return stamp
        time.sleep(0.001)


def format_hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


class ProgressTracker:
    """控制台实时进度；日志先保存在内存，结束时统一写盘。"""
    def __init__(self, total_tasks: int):
        self.total = int(total_tasks)
        self.completed = 0
        self.start = time.perf_counter()
        self.lines = []
        self.last_stage = "初始化"
        self.log("实验一启动")

    def log(self, message: str, force: bool = True):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elapsed = time.perf_counter() - self.start
        remaining = 0.0
        if self.completed > 0 and self.total > self.completed:
            remaining = elapsed / self.completed * (self.total - self.completed)
        line = (f"[{now}] {message} | 总任务: {self.total} | 已完成: {self.completed} "
                f"| 剩余: {max(0, self.total-self.completed)} | 已耗时: {format_hms(elapsed)} "
                f"| 预计剩余: {format_hms(remaining)}")
        self.lines.append(line)
        if force:
            print(line, flush=True)

    def advance(self, stage: str, n: int = 1, force: bool = False):
        self.completed += int(n)
        self.last_stage = stage
        should_print = force or self.completed >= self.total or self.completed % PROGRESS_PRINT_EVERY == 0
        if should_print:
            self.log(stage, force=True)

    def finish(self):
        elapsed = time.perf_counter() - self.start
        self.completed = min(self.completed, self.total)
        self.log(f"实验一运行结束；结束时间: {datetime.now():%Y-%m-%d %H:%M:%S}；总耗时: {format_hms(elapsed)}")


def to_builtin(obj):
    """递归转换NumPy对象；复数保存为real/imag/abs，绝不丢弃虚部。"""
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (complex, np.complexfloating)):
        z = complex(obj)
        return {"__type__": "complex", "real": float(z.real),
                "imag": float(z.imag), "abs": float(abs(z))}
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def write_csv(path: Path, rows):
    """一次性写出CSV；字段按第一行顺序确定。"""
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            clean = {k: csv_value(v) for k, v in row.items()}
            writer.writerow(clean)


def csv_value(v):
    if isinstance(v, (np.floating, float)):
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        return json.dumps(to_builtin(v), ensure_ascii=False)
    if isinstance(v, complex):
        return json.dumps(to_builtin(v), ensure_ascii=False)
    return v


def write_json(path: Path, payload):
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_builtin(payload), f, ensure_ascii=False, indent=2, allow_nan=False)


# =============================================================================
# 3. 模型核心函数：严格按论文第3.2—3.3节DFE线性化公式实现
# =============================================================================

def baseline_residence_matrix(q):
    """DFE基准居住时间矩阵 Pi_0，行表示居民来源斑块，列表示地理目的斑块。"""
    q1, q2 = map(float, q)
    return np.array([[1.0-q1, q1], [q2, 1.0-q2]], dtype=float)


def dfe_matrices(N, beta, gamma, q):
    """返回Pi0、在场人口N_present、B、A、K、R0。"""
    N = np.asarray(N, dtype=float)
    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    Pi0 = baseline_residence_matrix(q)
    N_present = Pi0.T @ N
    # B[j,k] = pi^0_{k j} N_k / N_j^0；行=地理区域，列=居民来源
    B = (Pi0.T * N[np.newaxis, :]) / N_present[:, np.newaxis]
    # A = Pi0 D_beta B；对应论文式(28)
    A = Pi0 @ np.diag(beta) @ B
    # K = A D_gamma^{-1}；对应论文式(31)
    K = A @ np.diag(1.0 / gamma)
    # 正2x2矩阵的Perron根显式表达式，对应论文式(34)
    disc = (K[0, 0] - K[1, 1])**2 + 4.0*K[0, 1]*K[1, 0]
    rho = 0.5*(K[0, 0] + K[1, 1] + math.sqrt(max(0.0, disc)))
    return {"Pi0": Pi0, "N_present": N_present, "B": B, "A": A, "K": K, "R0": float(rho)}


def dfe_jacobian(N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP):
    """论文式(42)的完整六维DFE Jacobian，状态顺序(x1,x2,P1,P2,F1,F2)。"""
    mats = dfe_matrices(N, beta, gamma, q)
    A, B = mats["A"], mats["B"]
    sigma = np.asarray(sigma, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    delta = np.asarray(delta, dtype=float)
    eta = np.asarray(eta, dtype=float)
    G = np.array([[omega, 1.0-omega], [1.0-omega, omega]], dtype=float) / KP
    J = np.zeros((6, 6), dtype=float)
    J[0:2, 0:2] = A - np.diag(gamma)
    J[2:4, 0:2] = np.diag(sigma) @ B
    J[2:4, 2:4] = -np.diag(sigma)
    J[4:6, 2:4] = np.diag(alpha*eta) @ G
    J[4:6, 4:6] = -np.diag(delta)
    return J


def infection_spectral_abscissa(A, gamma):
    eig = np.linalg.eigvals(A - np.diag(gamma))
    return float(np.max(eig.real)), eig


def phi(P, KP):
    P = np.asarray(P, dtype=float)
    return P / (KP + P)


def transient_components(X, N, beta, q, eta, omega, KP):
    """从六维瞬态状态计算Pi、xbar、Theta、出行减少比例。"""
    x = np.asarray(X[0:2], dtype=float)
    P = np.asarray(X[2:4], dtype=float)
    F = np.asarray(X[4:6], dtype=float)
    ph = phi(P, KP)
    theta12 = omega*ph[0] + (1.0-omega)*ph[1]
    theta21 = omega*ph[1] + (1.0-omega)*ph[0]
    theta = np.array([theta12, theta21])
    r = np.asarray(eta)*(1.0-F)*theta
    q1, q2 = q
    pi12 = q1*(1.0-r[0])
    pi21 = q2*(1.0-r[1])
    Pi = np.array([[1.0-pi12, pi12], [pi21, 1.0-pi21]], dtype=float)
    present = Pi.T @ np.asarray(N, dtype=float)
    xbar = (Pi.T @ (np.asarray(N, dtype=float)*x)) / present
    return Pi, present, xbar, theta, r, np.array([pi12, pi21])


def full_ode_rhs(t, X, N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP):
    """完整六维瞬态ODE；风险感知由地理有效感染率xbar驱动。"""
    x = np.asarray(X[0:2], dtype=float)
    P = np.asarray(X[2:4], dtype=float)
    F = np.asarray(X[4:6], dtype=float)
    Pi, present, xbar, theta, r, pi = transient_components(X, N, beta, q, eta, omega, KP)
    lam = Pi @ (np.asarray(beta, dtype=float)*xbar)
    dx = (1.0-x)*lam - np.asarray(gamma, dtype=float)*x
    dP = np.asarray(sigma, dtype=float)*(xbar-P)
    dF = np.asarray(alpha, dtype=float)*r - np.asarray(delta, dtype=float)*F
    return np.concatenate([dx, dP, dF])


def dfe_jacobian_fd(N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP, h):
    """在DFE处对完整六维ODE做中心有限差分，独立核验解析Jacobian。"""
    X0 = np.zeros(6, dtype=float)
    Jfd = np.zeros((6, 6), dtype=float)
    args = (N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP)
    for j in range(6):
        xp = X0.copy(); xm = X0.copy()
        xp[j] += h; xm[j] -= h
        fp = full_ode_rhs(0.0, xp, *args)
        fm = full_ode_rhs(0.0, xm, *args)
        Jfd[:, j] = (fp-fm)/(2.0*h)
    return Jfd


# =============================================================================
# 4. 并行工作函数：每个任务相互独立
# =============================================================================

def beta_scan_worker(job):
    c, N, beta0, gamma, q, baseline_R0 = job
    beta = np.asarray(beta0, dtype=float)*float(c)
    mats = dfe_matrices(N, beta, gamma, q)
    s, eig_inf = infection_spectral_abscissa(mats["A"], gamma)
    R0 = mats["R0"]
    if R0 < 1.0-THRESHOLD_CLASS_TOL:
        cls = "subcritical"
    elif R0 > 1.0+THRESHOLD_CLASS_TOL:
        cls = "supercritical"
    else:
        cls = "critical"
    return {"c_beta": float(c), "beta1": float(beta[0]), "beta2": float(beta[1]),
            "R0": float(R0), "R0_linear_prediction": float(c*baseline_R0),
            "infected_spectral_abscissa": float(s),
            "infected_eigenvalue_1_real": float(eig_inf[0].real),
            "infected_eigenvalue_1_imag": float(eig_inf[0].imag),
            "infected_eigenvalue_2_real": float(eig_inf[1].real),
            "infected_eigenvalue_2_imag": float(eig_inf[1].imag),
            "threshold_class": cls}


def behavior_worker(job):
    case_id, beh, N, beta, gamma, q, baseline_R0 = job
    mats = dfe_matrices(N, beta, gamma, q)
    s, _ = infection_spectral_abscissa(mats["A"], gamma)
    J = dfe_jacobian(N, beta, gamma, q, beh["sigma"], beh["alpha"], beh["delta"],
                     beh["eta"], beh["omega"], beh["KP"])
    eig = np.linalg.eigvals(J)
    return {"case_id": int(case_id), "alpha1": beh["alpha"][0], "alpha2": beh["alpha"][1],
            "delta1": beh["delta"][0], "delta2": beh["delta"][1],
            "eta1": beh["eta"][0], "eta2": beh["eta"][1],
            "sigma1": beh["sigma"][0], "sigma2": beh["sigma"][1],
            "omega": beh["omega"], "KP": beh["KP"],
            "R0": mats["R0"], "R0_abs_difference_from_baseline": abs(mats["R0"]-baseline_R0),
            "infected_spectral_abscissa": s,
            "full_DFE_spectral_abscissa": float(np.max(eig.real))}


def auxiliary_worker(job):
    kind, value, N0, beta0, gamma, q0 = job
    N = np.asarray(N0, dtype=float).copy()
    beta = np.asarray(beta0, dtype=float).copy()
    q = list(q0)
    if kind == "beta2_beta1_ratio":
        beta[1] = float(value)*beta[0]
    elif kind == "N1_N2_ratio":
        total = float(np.sum(N))
        ratio = float(value)
        N[0] = total*ratio/(1.0+ratio)
        N[1] = total/(1.0+ratio)
    elif kind == "q1":
        q[0] = float(value)
    elif kind == "q2":
        q[1] = float(value)
    mats = dfe_matrices(N, beta, gamma, q)
    s, _ = infection_spectral_abscissa(mats["A"], gamma)
    return {"scan_parameter": kind, "scan_value": float(value),
            "N1": float(N[0]), "N2": float(N[1]), "beta1": float(beta[0]), "beta2": float(beta[1]),
            "q1": float(q[0]), "q2": float(q[1]), "R0": mats["R0"],
            "critical_beta_multiplier": 1.0/mats["R0"],
            "infected_spectral_abscissa_at_c_beta_1": s}


def ode_scenario_worker(job):
    scenario_name, c, N, beta0, gamma, q, sigma, alpha, delta, eta, omega, KP = job
    beta = np.asarray(beta0, dtype=float)*float(c)
    y0 = np.array([INITIAL_X[0], INITIAL_X[1], INITIAL_P[0], INITIAL_P[1], INITIAL_F[0], INITIAL_F[1]], dtype=float)
    t_eval = np.linspace(0.0, ODE_T_END, ODE_OUTPUT_POINTS)
    rhs_args = (N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP)
    sol = solve_ivp(lambda t, y: full_ode_rhs(t, y, *rhs_args),
                    (0.0, ODE_T_END), y0, method="DOP853", t_eval=t_eval,
                    rtol=ODE_RTOL, atol=ODE_ATOL)
    if not sol.success:
        raise RuntimeError(f"ODE scenario {scenario_name} failed: {sol.message}")
    rows = []
    weighted_prev = []
    for k, t in enumerate(sol.t):
        X = sol.y[:, k]
        Pi, present, xbar, theta, r, pi = transient_components(X, N, beta, q, eta, omega, KP)
        x1, x2, P1, P2, F1, F2 = map(float, X)
        I_total = float(np.dot(N, X[:2])/np.sum(N))
        weighted_prev.append(I_total)
        rows.append({"scenario": scenario_name, "c_beta": float(c), "R0_target": float(SCENARIO_R0_TARGETS[scenario_name]),
                     "time": float(t), "x1": x1, "x2": x2, "P1": P1, "P2": P2, "F1": F1, "F2": F2,
                     "xbar1": float(xbar[0]), "xbar2": float(xbar[1]),
                     "pi12": float(pi[0]), "pi21": float(pi[1]),
                     "present_population_1": float(present[0]), "present_population_2": float(present[1]),
                     "weighted_resident_prevalence": I_total})
    weighted_prev = np.asarray(weighted_prev)
    fit_mask = (sol.t >= GROWTH_FIT_T_MIN) & (sol.t <= GROWTH_FIT_T_MAX) & (weighted_prev > 0)
    slope = float(np.polyfit(sol.t[fit_mask], np.log(weighted_prev[fit_mask]), 1)[0]) if np.count_nonzero(fit_mask) >= 5 else float("nan")
    mats = dfe_matrices(N, beta, gamma, q)
    s, _ = infection_spectral_abscissa(mats["A"], gamma)
    summary = {"scenario": scenario_name, "c_beta": float(c), "R0": mats["R0"],
               "infected_spectral_abscissa": s,
               "numerical_early_log_growth_rate": slope,
               "growth_rate_fit_difference": abs(slope-s),
               "initial_weighted_prevalence": float(weighted_prev[0]),
               "final_weighted_prevalence": float(weighted_prev[-1]),
               "final_to_initial_ratio": float(weighted_prev[-1]/weighted_prev[0]),
               "ode_success": bool(sol.success), "ode_nfev": int(sol.nfev)}
    return {"summary": summary, "rows": rows}


def selected_dfe_eigen_worker(job):
    name, c, target, N, beta0, gamma, q, sigma, alpha, delta, eta, omega, KP = job
    beta = np.asarray(beta0, dtype=float)*float(c)
    J = dfe_jacobian(N, beta, gamma, q, sigma, alpha, delta, eta, omega, KP)
    eig = np.linalg.eigvals(J)
    mats = dfe_matrices(N, beta, gamma, q)
    s, inf_eig = infection_spectral_abscissa(mats["A"], gamma)
    rows = []
    for i, z in enumerate(eig):
        rows.append({"scenario": name, "c_beta": float(c), "R0": mats["R0"],
                     "eigenvalue_index": i+1, "real_part": float(z.real), "imaginary_part": float(z.imag),
                     "modulus": float(abs(z)), "is_zero_within_tolerance": bool(abs(z) < EIGENVALUE_ZERO_TOL),
                     "infected_block_spectral_abscissa": s})
    return {"scenario": name, "c_beta": float(c), "R0": mats["R0"],
            "infected_spectral_abscissa": s,
            "full_DFE_spectral_abscissa": float(np.max(eig.real)),
            "zero_eigenvalue_count": int(np.sum(np.abs(eig) < EIGENVALUE_ZERO_TOL)),
            "other_eigenvalue_max_real": float(np.max(eig.real[np.abs(eig) >= EIGENVALUE_ZERO_TOL])) if np.any(np.abs(eig) >= EIGENVALUE_ZERO_TOL) else None,
            "eigenvalues": eig, "rows": rows, "J": J}


def run_jobs(worker, jobs, progress: ProgressTracker, stage: str):
    """执行无顺序依赖任务；Windows多进程由__main__保护。"""
    results = []
    total = len(jobs)
    if PARALLEL_ENABLED and total > 1 and MAX_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            for i, result in enumerate(executor.map(worker, jobs, chunksize=PARALLEL_CHUNKSIZE), start=1):
                results.append(result)
                progress.advance(f"{stage}: {i}/{total} 完成", force=(i == total))
    else:
        for i, job in enumerate(jobs, start=1):
            results.append(worker(job))
            progress.advance(f"{stage}: {i}/{total} 完成", force=(i == total))
    return results


# =============================================================================
# 5. 主图：Figure 1，三个面板，尺寸固定7.2 x 4.8英寸
# =============================================================================

def create_figure1(beta_rows, trajectory_rows, c_critical, out_stem: Path):
    fig, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE)
    ax1, ax2, ax3 = axes

    cvals = np.array([r["c_beta"] for r in beta_rows])
    rvals = np.array([r["R0"] for r in beta_rows])
    svals = np.array([r["infected_spectral_abscissa"] for r in beta_rows])

    ax1.plot(cvals, rvals, linewidth=1.6, label=r"$\mathcal{R}_0(c_\beta)$")
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.9, label=r"$\mathcal{R}_0=1$")
    ax1.axvline(c_critical, color="gray", linestyle=":", linewidth=1.0)
    ax1.scatter([c_critical], [1.0], s=18, zorder=5)
    ax1.annotate(f"$c_\\beta^{{crit}}={c_critical:.3f}$", (c_critical, 1.0),
                 xytext=(5, 10), textcoords="offset points", fontsize=6.5)
    ax1.set_xlabel(r"Transmission multiplier $c_\beta$")
    ax1.set_ylabel(r"Basic reproduction number $\mathcal{R}_0$")
    ax1.set_title("A. Reproduction number")
    ax1.grid(True, linewidth=0.45)
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax1.legend(loc="upper left", frameon=False)

    ax2.plot(cvals, svals, linewidth=1.6, label=r"$s(A-D_\gamma)$")
    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9, label=r"$s=0$")
    ax2.axvline(c_critical, color="gray", linestyle=":", linewidth=1.0)
    ax2.scatter([c_critical], [0.0], s=18, zorder=5)
    ax2.annotate(f"$c_\\beta^{{crit}}={c_critical:.3f}$", (c_critical, 0.0),
                 xytext=(5, 10), textcoords="offset points", fontsize=6.5)
    ax2.set_xlabel(r"Transmission multiplier $c_\beta$")
    ax2.set_ylabel("Spectral abscissa")
    ax2.set_title("B. DFE invasion eigenvalue")
    ax2.grid(True, linewidth=0.45)
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax2.legend(loc="best", frameon=False)

    # C面板：仅展示居民感染率x1,x2；xbar1,xbar2同步完整保存于轨迹CSV。
    style = {
        "subcritical": {"linestyle": "-", "alpha": 0.95},
        "supercritical": {"linestyle": "--", "alpha": 0.95},
    }
    for scenario in ("subcritical", "supercritical"):
        rows = [r for r in trajectory_rows if r["scenario"] == scenario]
        rows.sort(key=lambda r: r["time"])
        if not rows:
            continue
        tt = np.array([r["time"] for r in rows])
        x1 = np.array([r["x1"] for r in rows])
        x2 = np.array([r["x2"] for r in rows])
        R0_target = SCENARIO_R0_TARGETS[scenario]
        ax3.semilogy(tt, x1, linestyle=style[scenario]["linestyle"], linewidth=1.35,
                     label=fr"$x_1$, {scenario}, $\mathcal{{R}}_0={R0_target:.3f}$")
        ax3.semilogy(tt, x2, linestyle=style[scenario]["linestyle"], linewidth=1.35,
                     label=fr"$x_2$, {scenario}, $\mathcal{{R}}_0={R0_target:.3f}$")
    ax3.set_xlabel("Time (days)")
    ax3.set_ylabel("Resident prevalence (log scale)")
    ax3.set_title("C. Early infection trajectories")
    ax3.grid(True, which="both", linewidth=0.45)
    ax3.legend(loc="best", frameon=False, fontsize=5.4)
    ax3.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    fig.suptitle("Basic Reproduction Number and Epidemic Invasion Threshold", fontsize=9.5, y=0.985)
    fig.tight_layout(pad=1.0, w_pad=1.0, rect=(0.0, 0.0, 1.0, 0.925))
    paths = {}
    if SAVE_PNG:
        p = out_stem.with_suffix(".png")
        fig.savefig(p, dpi=FIGURE_DPI, format="png", transparent=True)
        paths["png"] = str(p)
    if SAVE_EPS:
        p = out_stem.with_suffix(".eps")
        fig.savefig(p, dpi=FIGURE_DPI, format="eps")
        paths["eps"] = str(p)
    if SAVE_PDF:
        p = out_stem.with_suffix(".pdf")
        fig.savefig(p, dpi=FIGURE_DPI, format="pdf", transparent=True)
        paths["pdf"] = str(p)
    plt.close(fig)
    return paths


# =============================================================================
# 6. 参数记录和结果报告
# =============================================================================

def parameter_text(stamp, out_dir):
    return f"""Experiment 1 - Parameter Record\n\
Script: experiment1_invasion_threshold.py\nTimestamp: {stamp}\nOutput directory: {out_dir}\n\n[Baseline epidemiological parameters]\nN = {N_BASE}\nbeta = {BETA_BASE}\ngamma = {GAMMA_BASE}\nq = {Q_BASE}\n\n[Behavioral parameters]\nsigma = {SIGMA_BASE}\nalpha = {ALPHA_BASE}\ndelta = {DELTA_BASE}\neta = {ETA_BASE}\nomega = {OMEGA_BASE}\nKP = {KP_BASE}\n\n[Main scan]\nbeta_multiplier_range = ({BETA_MULT_MIN}, {BETA_MULT_MAX})\nbeta_multiplier_count = {BETA_MULT_COUNT}\n\n[Early invasion ODE]\nmethod = DOP853\nt_end = {ODE_T_END}\noutput_points = {ODE_OUTPUT_POINTS}\nrtol = {ODE_RTOL}\natol = {ODE_ATOL}\ninitial_x = {INITIAL_X}\ninitial_P = {INITIAL_P}\ninitial_F = {INITIAL_F}\nsubcritical_target_R0 = {SUBCRITICAL_R0_TARGET}\nsupercritical_target_R0 = {SUPERCRITICAL_R0_TARGET}\n\n[Behavior invariance test]\nrandom_cases = {BEHAVIOR_RANDOM_CASES}\nrandom_seed = {RANDOM_SEED}\n\n[Auxiliary scans]\nbeta2_beta1_ratio = {BETA_RATIO_RANGE}, points={AUX_SCAN_POINTS}\nN1_N2_ratio = {POP_RATIO_RANGE}, total_population fixed, points={AUX_SCAN_POINTS}\nq1 = {Q1_RANGE}, points={AUX_SCAN_POINTS}\nq2 = {Q2_RANGE}, points={AUX_SCAN_POINTS}\n\n[Computing]\nparallel_enabled = {PARALLEL_ENABLED}\nmax_workers = {MAX_WORKERS}\nCPU logical count = {os.cpu_count()}\nPython = {sys.version}\nPlatform = {platform.platform()}\nNumPy = {np.__version__}\nSciPy = {__import__('scipy').__version__}\nMatplotlib = {matplotlib.__version__}
Requested font = {FONT_NAME}
Actual font = {ACTUAL_FONT_NAME}\n\n[Model formula reference]\nPi0 = [[1-q1, q1], [q2, 1-q2]]\nN_present = Pi0.T @ N\nB[j,k] = Pi0[k,j] * N[k] / N_present[j]\nA = Pi0 @ diag(beta) @ B\nK = A @ diag(1/gamma)\nR0 = spectral_radius(K)\nDFE infected block = A - diag(gamma)\nDFE Jacobian follows manuscript Eq. (42).\n"""


def summary_text(summary):
    lines = []
    lines.append("实验一：基本再生数与疾病入侵阈值 / Experiment 1 Report")
    lines.append("="*88)
    lines.append(f"R0_baseline = {summary['R0_baseline']:.12g}")
    lines.append(f"infected_spectral_abscissa_baseline = {summary['infected_spectral_abscissa_baseline']:.12g}")
    lines.append(f"critical_beta_multiplier = {summary['critical_beta_multiplier']:.12g}")
    lines.append(f"R0_scaling_max_abs_error = {summary['R0_scaling_max_abs_error']:.12g}")
    lines.append(f"behavior_R0_max_abs_difference = {summary['behavior_R0_max_abs_difference']:.12g}")
    lines.append(f"DFE_Jacobian_FD_max_abs_error = {summary['DFE_Jacobian_FD_max_abs_error']:.12g}")
    lines.append("")
    lines.append("Selected DFE threshold scenarios:")
    for name, item in summary["threshold_scenarios"].items():
        lines.append(f"  {name}: c_beta={item['c_beta']:.9g}, R0={item['R0']:.9g}, "
                     f"infected_spectral_abscissa={item['infected_spectral_abscissa']:.9g}, "
                     f"full_spectral_abscissa={item['full_DFE_spectral_abscissa']:.9g}, "
                     f"zero_eigenvalue_count={item['zero_eigenvalue_count']}")
    lines.append("")
    lines.append("Early invasion ODE scenarios:")
    for item in summary["ode_scenarios"]:
        lines.append(f"  {item['scenario']}: R0={item['R0']:.9g}, "
                     f"linear_spectral_abscissa={item['infected_spectral_abscissa']:.9g}, "
                     f"fitted_early_growth_rate={item['numerical_early_log_growth_rate']:.9g}, "
                     f"final/initial={item['final_to_initial_ratio']:.9g}")
    lines.append("")
    lines.append(f"Total checks = {summary['total_checks']}")
    lines.append(f"Passed checks = {summary['passed_checks']}")
    lines.append(f"All checks passed = {summary['all_checks_passed']}")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("1. R0<1: DFE is locally exponentially asymptotically stable under the manuscript assumptions.")
    lines.append("2. R0>1: DFE is unstable.")
    lines.append("3. R0=1: DFE is nonhyperbolic with one simple zero eigenvalue; linearization alone does not decide nonlinear local stability.")
    lines.append("4. Behavioral parameters do not alter R0; sigma and delta can alter behavioral relaxation eigenvalues, but not the invasion threshold.")
    lines.append("5. R0>1 alone is not a proof of endemic equilibrium existence or uniqueness; these are treated in the next experiment/theoretical sections.")
    return "\n".join(lines) + "\n"


# =============================================================================
# 7. 主程序
# =============================================================================

BASE_R0_FOR_WORKERS = None
SCENARIO_R0_TARGETS = {"subcritical": SUBCRITICAL_R0_TARGET, "supercritical": SUPERCRITICAL_R0_TARGET}


def main():
    global BASE_R0_FOR_WORKERS
    script_name = Path(__file__).stem
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / RESULT_ROOT_NAME / EXPERIMENT_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = make_unique_timestamp(out_dir, script_name)
    out_stem = out_dir / f"{script_name}_{stamp}"

    # 预先精确计算总任务数，保证进度条总数与实际任务一致。
    beta_jobs_count = BETA_MULT_COUNT
    behavior_jobs_count = BEHAVIOR_RANDOM_CASES
    aux_jobs_count = 4*AUX_SCAN_POINTS
    threshold_jobs_count = 3
    validation_count = 10
    output_count = 5 + 3 + 1 + 2  # 5 CSV + 3图格式 + 1 JSON + 2 TXT
    total_tasks = 1 + beta_jobs_count + behavior_jobs_count + aux_jobs_count + 2 + threshold_jobs_count + validation_count + output_count
    progress = ProgressTracker(total_tasks)
    log_path = out_dir / f"{script_name}_日志_{stamp}.txt"
    parameter_path = out_dir / f"{script_name}_参数_{stamp}.txt"
    summary_path = out_dir / f"experiment1_summary_{stamp}.txt"

    try:
        N = np.array(N_BASE, dtype=float)
        beta0 = np.array(BETA_BASE, dtype=float)
        gamma = np.array(GAMMA_BASE, dtype=float)
        q = tuple(Q_BASE)
        sigma = np.array(SIGMA_BASE, dtype=float)
        alpha = np.array(ALPHA_BASE, dtype=float)
        delta = np.array(DELTA_BASE, dtype=float)
        eta = np.array(ETA_BASE, dtype=float)

        # ---------- Task 1：基准矩阵与R0 ----------
        baseline = dfe_matrices(N, beta0, gamma, q)
        BASE_R0_FOR_WORKERS = baseline["R0"]
        s_base, inf_eigs_base = infection_spectral_abscissa(baseline["A"], gamma)
        c_critical = 1.0/baseline["R0"]
        progress.advance("Task 1：DFE基准矩阵、下一代矩阵及R0计算完成", force=True)

        # ---------- Task 2：共同传播率倍数扫描 ----------
        beta_multipliers = np.linspace(BETA_MULT_MIN, BETA_MULT_MAX, BETA_MULT_COUNT)
        beta_jobs = [(float(c), N, beta0, gamma, q, baseline["R0"]) for c in beta_multipliers]
        beta_rows = run_jobs(beta_scan_worker, beta_jobs, progress, "Task 2：共同传播率扫描")
        beta_rows.sort(key=lambda r: r["c_beta"])
        scaling_error = max(abs(r["R0"] - r["c_beta"]*baseline["R0"]) for r in beta_rows)

        # ---------- Task 3：行为参数不变性随机测试 ----------
        rng = np.random.default_rng(RANDOM_SEED)
        behavior_jobs = []
        for i in range(BEHAVIOR_RANDOM_CASES):
            beh = {
                "alpha": rng.uniform(*ALPHA_RANDOM_RANGE, size=2),
                "delta": rng.uniform(*DELTA_RANDOM_RANGE, size=2),
                "eta": rng.uniform(*ETA_RANDOM_RANGE, size=2),
                "sigma": rng.uniform(*SIGMA_RANDOM_RANGE, size=2),
                "omega": float(rng.uniform(*OMEGA_RANDOM_RANGE)),
                "KP": float(rng.uniform(*KP_RANDOM_RANGE)),
            }
            behavior_jobs.append((i+1, beh, N, beta0, gamma, q, baseline["R0"]))
        behavior_rows = run_jobs(behavior_worker, behavior_jobs, progress, "Task 3：行为参数不变性随机检验")
        behavior_max_error = max(r["R0_abs_difference_from_baseline"] for r in behavior_rows)

        # ---------- Task 4：辅助参数扫描 ----------
        aux_jobs = []
        for v in np.linspace(*BETA_RATIO_RANGE, AUX_SCAN_POINTS):
            aux_jobs.append(("beta2_beta1_ratio", float(v), N, beta0, gamma, q))
        for v in np.linspace(*POP_RATIO_RANGE, AUX_SCAN_POINTS):
            aux_jobs.append(("N1_N2_ratio", float(v), N, beta0, gamma, q))
        for v in np.linspace(*Q1_RANGE, AUX_SCAN_POINTS):
            aux_jobs.append(("q1", float(v), N, beta0, gamma, q))
        for v in np.linspace(*Q2_RANGE, AUX_SCAN_POINTS):
            aux_jobs.append(("q2", float(v), N, beta0, gamma, q))
        auxiliary_rows = run_jobs(auxiliary_worker, aux_jobs, progress, "Task 4：辅助参数敏感性扫描")

        # ---------- Task 5：R0<1与R0>1的完整六维ODE轨迹 ----------
        c_sub = SUBCRITICAL_R0_TARGET/baseline["R0"]
        c_super = SUPERCRITICAL_R0_TARGET/baseline["R0"]
        ode_jobs = [
            ("subcritical", c_sub, N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE),
            ("supercritical", c_super, N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE),
        ]
        ode_results = run_jobs(ode_scenario_worker, ode_jobs, progress, "Task 5：早期入侵ODE情景")
        ode_summaries = [r["summary"] for r in ode_results]
        trajectory_rows = []
        for result in ode_results:
            trajectory_rows.extend(result["rows"])
        trajectory_rows.sort(key=lambda r: (r["scenario"], r["time"]))

        # ---------- Task 6：三个阈值情景的完整DFE特征值 ----------
        threshold_jobs = [
            ("subcritical", SUBCRITICAL_R0_TARGET/baseline["R0"], SUBCRITICAL_R0_TARGET,
             N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE),
            ("critical", c_critical, 1.0,
             N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE),
            ("supercritical", SUPERCRITICAL_R0_TARGET/baseline["R0"], SUPERCRITICAL_R0_TARGET,
             N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE),
        ]
        threshold_results = run_jobs(selected_dfe_eigen_worker, threshold_jobs, progress, "Task 6：DFE六维特征值情景")
        threshold_summaries = {r["scenario"]: {k: v for k, v in r.items() if k not in ("eigenvalues", "rows", "J")}
                               for r in threshold_results}
        eigen_rows = []
        for r in threshold_results:
            eigen_rows.extend(r["rows"])

        # ---------- Task 7：独立数值验证 ----------
        checks = []
        def add_check(name, passed, value, criterion):
            checks.append({"name": name, "passed": bool(passed), "value": to_builtin(value), "criterion": criterion})
            progress.advance(f"Task 7：{name} {'通过' if passed else '未通过'}", force=True)

        # 7.1 基准R0和矩阵正性
        add_check("Baseline next-generation matrix is positive",
                  bool(np.all(baseline["K"] > 0)), baseline["K"].tolist(), "all K entries > 0")
        # 7.2 B行和为1
        add_check("DFE resident-to-geographical mapping B is row-stochastic",
                  bool(np.max(np.abs(np.sum(baseline["B"], axis=1)-1.0)) < MATRIX_ROW_SUM_TOL),
                  np.sum(baseline["B"], axis=1).tolist(), f"row-sum error < {MATRIX_ROW_SUM_TOL}")
        # 7.3 R0线性缩放
        add_check("R0(c_beta) equals c_beta times baseline R0",
                  bool(scaling_error < SCALING_CHECK_TOL), scaling_error, f"max error < {SCALING_CHECK_TOL}")
        # 7.4 行为参数不变性
        add_check("Behavioral parameters do not change R0",
                  bool(behavior_max_error < SCALING_CHECK_TOL), behavior_max_error,
                  f"max absolute R0 difference < {SCALING_CHECK_TOL}")
        # 7.5 阈值三种情景的符号关系
        sub = threshold_summaries["subcritical"]
        cri = threshold_summaries["critical"]
        sup = threshold_summaries["supercritical"]
        threshold_sign_ok = (sub["infected_spectral_abscissa"] < 0.0 and
                             sup["infected_spectral_abscissa"] > 0.0 and
                             abs(cri["infected_spectral_abscissa"]) < EIGENVALUE_ZERO_TOL)
        add_check("Infected-block spectral abscissa changes sign at R0=1", threshold_sign_ok,
                  {"subcritical": sub["infected_spectral_abscissa"],
                   "critical": cri["infected_spectral_abscissa"],
                   "supercritical": sup["infected_spectral_abscissa"]}, "negative / zero / positive")
        # 7.6 临界DFE一个简单零特征值
        add_check("Critical DFE has exactly one zero eigenvalue", cri["zero_eigenvalue_count"] == 1,
                  cri["zero_eigenvalue_count"], "exactly one eigenvalue within zero tolerance")
        # 7.7 解析DFE Jacobian与有限差分
        J_analytic = dfe_jacobian(N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE)
        J_fd = dfe_jacobian_fd(N, beta0, gamma, q, sigma, alpha, delta, eta, OMEGA_BASE, KP_BASE, JACOBIAN_FD_STEP)
        jac_fd_error = float(np.max(np.abs(J_analytic-J_fd)))
        add_check("Analytic DFE Jacobian agrees with central finite differences",
                  jac_fd_error < JACOBIAN_FD_TOL, jac_fd_error, f"max abs error < {JACOBIAN_FD_TOL}")
        # 7.8 ODE方向一致性
        ode_by_name = {r["scenario"]: r for r in ode_summaries}
        ode_direction_ok = (ode_by_name["subcritical"]["final_to_initial_ratio"] < 1.0-ODE_DIRECTION_TOL and
                            ode_by_name["supercritical"]["final_to_initial_ratio"] > 1.0+ODE_DIRECTION_TOL)
        add_check("Early ODE trajectories agree with sub/supercritical invasion directions",
                  ode_direction_ok,
                  {k: v["final_to_initial_ratio"] for k, v in ode_by_name.items()},
                  "subcritical final/initial < 1 and supercritical final/initial > 1")
        # 7.9 完整六维特征值应等于感染块特征值与四个行为特征值的并集
        expected_eigs = np.concatenate([np.linalg.eigvals(baseline["A"]-np.diag(gamma)), -sigma, -delta])
        actual_eigs = np.linalg.eigvals(J_analytic)
        # 复特征值按实部、虚部排序后比较，避免特征值排列顺序不同造成假误差
        expected_sorted = np.array(sorted(expected_eigs, key=lambda z: (round(float(np.real(z)), 12), round(float(np.imag(z)), 12))))
        actual_sorted = np.array(sorted(actual_eigs, key=lambda z: (round(float(np.real(z)), 12), round(float(np.imag(z)), 12))))
        eig_structure_error = float(np.max(np.abs(expected_sorted-actual_sorted)))
        add_check("Full DFE spectrum matches the block-triangular eigenvalue decomposition",
                  eig_structure_error < 1.0e-10, eig_structure_error, "max matched eigenvalue error < 1e-10")
        # 7.10 扫描全区间内，除阈值容差带外，谱横坐标符号应与R0-1一致
        sign_rows = [r for r in beta_rows if abs(r["R0"]-1.0) > THRESHOLD_CLASS_TOL]
        scan_sign_ok = all((r["R0"]-1.0)*r["infected_spectral_abscissa"] > 0.0 for r in sign_rows)
        add_check("Spectral-abscissa sign agrees with R0 threshold over the full scan",
                  scan_sign_ok, len(sign_rows), "all noncritical scan points have matching signs")

        passed_checks = sum(1 for c in checks if c["passed"])
        all_passed = passed_checks == len(checks)
        summary = {
            "experiment": "Experiment 1: Basic Reproduction Number and Epidemic Invasion Threshold",
            "timestamp": stamp,
            "baseline_parameters": {"N": N, "beta": beta0, "gamma": gamma, "q": q,
                                    "sigma": sigma, "alpha": alpha, "delta": delta, "eta": eta,
                                    "omega": OMEGA_BASE, "KP": KP_BASE},
            "baseline_matrices": baseline,
            "R0_baseline": baseline["R0"],
            "infected_spectral_abscissa_baseline": s_base,
            "infected_block_eigenvalues_baseline": inf_eigs_base,
            "critical_beta_multiplier": c_critical,
            "R0_scaling_max_abs_error": scaling_error,
            "behavior_R0_max_abs_difference": behavior_max_error,
            "DFE_Jacobian": J_analytic,
            "DFE_Jacobian_eigenvalues_baseline": np.linalg.eigvals(J_analytic),
            "DFE_Jacobian_FD_max_abs_error": jac_fd_error,
            "DFE_spectrum_structure_max_abs_error": eig_structure_error,
            "threshold_scenarios": threshold_summaries,
            "ode_scenarios": ode_summaries,
            "auxiliary_scan_counts": {"beta2_beta1_ratio": AUX_SCAN_POINTS, "N1_N2_ratio": AUX_SCAN_POINTS,
                                      "q1": AUX_SCAN_POINTS, "q2": AUX_SCAN_POINTS},
            "behavior_random_cases": BEHAVIOR_RANDOM_CASES,
            "checks": checks,
            "total_checks": len(checks),
            "passed_checks": passed_checks,
            "all_checks_passed": all_passed,
            "interpretation_boundary": "R0=1 is nonhyperbolic; linearization alone does not determine nonlinear local stability. R0>1 alone does not prove endemic equilibrium existence or uniqueness."
        }

        # ---------- Task 8：批量输出CSV ----------
        csv_specs = [
            ("r0_beta_multiplier_scan", beta_rows),
            ("early_invasion_trajectories", trajectory_rows),
            ("behavior_parameter_invariance", behavior_rows),
            ("auxiliary_parameter_sensitivity", auxiliary_rows),
            ("dfe_eigenvalues", eigen_rows),
        ]
        for name, rows in csv_specs:
            write_csv(out_dir / f"{name}_{stamp}.csv", rows)
            progress.advance(f"Task 8：写入{name}.csv", force=True)

        # ---------- Task 9：输出Figure 1三种格式 ----------
        figure_dir = out_dir / f"run_{stamp}"
        figure_dir.mkdir(exist_ok=False)
        figure_paths = create_figure1(beta_rows, trajectory_rows, c_critical,
                                      figure_dir / EXPERIMENT_FOLDER)
        for fmt in ("png", "eps", "pdf"):
            if fmt in figure_paths:
                progress.advance(f"Task 9：Figure 1 {fmt.upper()}生成完成", force=True)

        # ---------- Task 10：JSON、参数TXT、总结TXT ----------
        summary["figure_paths"] = figure_paths
        summary["output_directory"] = str(out_dir)
        json_path = out_dir / f"experiment1_results_{stamp}.json"
        write_json(json_path, summary)
        progress.advance("Task 10：完整精度JSON保存完成", force=True)

        parameter_path.write_text(parameter_text(stamp, out_dir), encoding="utf-8")
        progress.advance("Task 10：参数记录TXT保存完成", force=True)

        summary_path.write_text(summary_text(summary), encoding="utf-8")
        progress.advance("Task 10：实验结果总结TXT保存完成", force=True)

        progress.finish()
        log_path.write_text("\n".join(progress.lines)+"\n", encoding="utf-8")

        print("\n" + "="*88)
        print("EXPERIMENT 1 COMPLETED")
        print(f"R0 baseline                         = {baseline['R0']:.12f}")
        print(f"Infected spectral abscissa         = {s_base:.12f}")
        print(f"Critical beta multiplier           = {c_critical:.12f}")
        print(f"R0 scaling max error               = {scaling_error:.3e}")
        print(f"Behavioral invariance max error    = {behavior_max_error:.3e}")
        print(f"DFE Jacobian finite-difference err = {jac_fd_error:.3e}")
        print(f"Checks passed                      = {passed_checks}/{len(checks)}")
        print(f"Output directory                   = {out_dir}")
        print("="*88)

        # 任务总数若与预估有细微差异，明确记录，不影响计算结果。
        if progress.completed != progress.total:
            print(f"[NOTICE] Progress counter: {progress.completed}/{progress.total}; please inspect task accounting.")

        del beta_rows, behavior_rows, auxiliary_rows, trajectory_rows, eigen_rows, ode_results
        gc.collect()
        return 0 if all_passed else 2

    except Exception as exc:
        err = traceback.format_exc()
        progress.log(f"程序异常终止：{type(exc).__name__}: {exc}", force=True)
        progress.lines.append(err)
        try:
            log_path.write_text("\n".join(progress.lines)+"\n", encoding="utf-8")
        except Exception:
            pass
        print(err, flush=True)
        gc.collect()
        return 1


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
