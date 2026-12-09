# -*- coding: utf-8 -*-
"""
实验名称：基础模型程序验证模块（Basic Model Validation Module）
实验目的：
1. 验证两斑块 residence-time matrix、通勤比例、在场人口和有效感染率的基本性质；
2. 验证完整六维 SIS-行为耦合 ODE 的生物学可行性；
3. 验证平衡点内层移动固定点及其收缩条件；
4. 验证完整六维 ODE Jacobian、约化平衡方程 Jacobian 的解析导数；
5. 验证完整六维平衡残差与二维约化平衡方程残差的一致性；
6. 检查求解器精度改变后主要数值结果的稳定性。

说明：
- 状态变量顺序严格采用 X=(x1,x2,P1,P2,F1,F2)。
- x 表示居民感染率，xbar 表示地理区域内所有在场人员的有效感染率。
- 瞬态模拟直接求解完整六维 ODE；内层 mobility fixed point 只用于平衡点约化分析。
- 本模型只有 2x2 与 6x6 小矩阵，使用 NumPy dense linear algebra 比稀疏矩阵更快；
  若未来扩展为大量斑块，再改用 scipy.sparse。
- 本模块数据规模很小，先在内存中批量收集，最后集中写盘；无需硬盘分段缓存。

运行环境建议：Python 3.13, NumPy, SciPy, Matplotlib。
"""

# =============================================================================
# 0. 用户参数区（所有可修改参数集中在文件最前面，中文注释）
# =============================================================================

# ---------- CPU 并行设置 ----------
ENABLE_PARALLEL = True          # 是否启用多进程并行；Windows 下请保留 main guard
MAX_WORKERS = 8                 # 14700KF（20核28线程）建议先用 6—8 个进程
PARALLEL_MIN_JOBS = 3           # 独立任务少于该数量时自动采用串行
LIMIT_BLAS_THREADS = True       # 并行时将每个进程内部 BLAS 线程限制为 1，避免过度订阅

# ---------- 两斑块模型基准参数 ----------
# 以下数值来自 2026-12-01 数值模拟计划表的“现有工作基准”；正式论文使用前仍应与最终参数表核对。
N1 = 12000.0                    # Patch 1 常住人口
N2 = 8000.0                     # Patch 2 常住人口
BETA1 = 0.42                    # Patch 1 有效传播率
BETA2 = 0.30                    # Patch 2 有效传播率
GAMMA1 = 0.15                   # Patch 1 康复率
GAMMA2 = 0.13                   # Patch 2 康复率
SIGMA1 = 0.35                   # Patch 1 风险感知调整率
SIGMA2 = 0.28                   # Patch 2 风险感知调整率
KP = 0.25                       # 风险感知饱和参数 K_P
OMEGA = 0.65                    # 路线风险中起点区域风险的权重
ALPHA1 = 0.20                   # Patch 1 行为疲劳积累率
ALPHA2 = 0.25                   # Patch 2 行为疲劳积累率
DELTA1 = 0.10                   # Patch 1 行为疲劳恢复率
DELTA2 = 0.12                   # Patch 2 行为疲劳恢复率
Q1 = 0.18                       # Patch 1 居民基准跨区停留比例
Q2 = 0.12                       # Patch 2 居民基准跨区停留比例
ETA1 = 0.85                     # Patch 1 风险响应强度
ETA2 = 0.75                     # Patch 2 风险响应强度

# ---------- 初始条件与 ODE 仿真设置 ----------
RANDOM_SEED = 20261203          # 固定随机种子，确保可复现
N_RANDOM_FEASIBILITY_CASES = 8 # 独立随机初值轨迹数量
ODE_T_END = 160.0               # ODE 验证时间范围
ODE_N_OUTPUT = 401              # 统一输出时间点数量
ODE_METHOD = "DOP853"           # 高精度显式 Runge-Kutta 求解器
ODE_RTOL = 1.0e-9               # 常规 ODE 相对误差
ODE_ATOL = 1.0e-11              # 常规 ODE 绝对误差
ODE_BOUND_TOL = 1.0e-8          # 生物学可行性检查容许误差

# ---------- 固定点与平衡点求解精度 ----------
INNER_FP_TOL = 1.0e-13          # 内层移动固定点残差容差
INNER_FP_MAX_ITER = 20000       # 内层固定点最大迭代次数
ROOT_TOL_COARSE = 1.0e-9        # 平衡点求根的较宽松精度
ROOT_TOL_TIGHT = 1.0e-12        # 平衡点求根的严格精度
ROOT_MAX_NFEV = 2000            # 平衡点求根最大函数评价次数
POSITIVE_ROOT_MIN = 1.0e-8      # 正平衡点筛选阈值
ROOT_STARTS = (                 # 多起点求根；避免只找到疾病无关平衡点或非正根
    (0.60, 0.60),
    (0.80, 0.80),
    (0.90, 0.90),
    (0.70, 0.50),
)

# ---------- 有限差分与单元测试精度 ----------
FD_STEP = 1.0e-6                # 中心有限差分步长
JACOBIAN_ABS_TOL = 2.0e-7       # 解析 Jacobian 与有限差分的最大绝对误差阈值
REDUCED_JAC_ABS_TOL = 2.0e-6    # 约化 Jacobian 与有限差分的最大绝对误差阈值
IDENTITY_TOL = 1.0e-10          # 代数恒等式检查阈值
FP_RESIDUAL_TOL = 1.0e-11       # 固定点残差验收阈值
EQUILIBRIUM_RESIDUAL_TOL = 1.0e-8
SOLVER_STABILITY_TOL = 1.0e-5   # 精度改变前后轨迹差异阈值

# ---------- 输出与绘图设置 ----------
RESULT_ROOT_NAME = "result"    # 结果总目录
FIGURE_SIZE_SINGLE = (7.2, 4.8) # 单图固定尺寸；本程序使用一张 2x2 诊断图
FIGURE_DPI = 600                # PNG/EPS/PDF 输出 DPI
SAVE_FIGURES = True             # 是否保存诊断图
SAVE_CSV = True                 # 是否保存 CSV
SAVE_JSON = True                # 是否保存 JSON
SAVE_TEXT_REPORT = True         # 是否保存模型验证报告
SAVE_PARAMETER_RECORD = True    # 是否保存参数记录文档
SAVE_RUN_LOG = True             # 是否保存运行日志

# 在导入 NumPy 前设置线程环境变量，避免多进程时底层 BLAS 线程过度订阅。
import os
if LIMIT_BLAS_THREADS:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

# ---------- 模型参数打包 ----------
# 保持在参数区集中维护，后续实验可直接复制 model_core 部分并复用。
PARAMS = {
    "N": np.array([N1, N2], dtype=float),
    "beta": np.array([BETA1, BETA2], dtype=float),
    "gamma": np.array([GAMMA1, GAMMA2], dtype=float),
    "sigma": np.array([SIGMA1, SIGMA2], dtype=float),
    "KP": float(KP),
    "omega": float(OMEGA),
    "alpha": np.array([ALPHA1, ALPHA2], dtype=float),
    "delta": np.array([DELTA1, DELTA2], dtype=float),
    "q": np.array([Q1, Q2], dtype=float),
    "eta": np.array([ETA1, ETA2], dtype=float),
}

# 限制多进程中的底层数学库线程数，避免 8 个进程各自再启动大量线程。
import os
if LIMIT_BLAS_THREADS:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# =============================================================================
# 1. 标准库与第三方库导入
# =============================================================================

import csv
import gc
import json
import math
import multiprocessing as mp
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import root

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib import font_manager

try:
    from threadpoolctl import threadpool_limits
except Exception:
    threadpool_limits = None


# =============================================================================
# 2. 通用工具与运行进度管理
# =============================================================================


def script_name_from_file():
    """取得脚本名；在交互环境中提供稳定回退名称。"""
    try:
        return Path(__file__).stem
    except NameError:
        return "basic_model_validation"


SCRIPT_NAME = script_name_from_file()


def format_hms(seconds):
    """将秒数格式化为 HH:MM:SS。"""
    if seconds is None or not np.isfinite(seconds):
        return "--:--:--"
    seconds = max(0, int(round(float(seconds))))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class ProgressReporter:
    """控制台分段进度；日志先缓存在内存中，运行结束后一次性写盘。"""

    def __init__(self, total_tasks):
        self.total = int(total_tasks)
        self.completed = 0
        self.start_datetime = datetime.now()
        self.start_clock = time.perf_counter()
        self.lines = []
        self.emit("程序启动")

    def emit(self, message):
        elapsed = time.perf_counter() - self.start_clock
        remaining_tasks = max(0, self.total - self.completed)
        if self.completed > 0:
            eta = elapsed / self.completed * remaining_tasks
        else:
            eta = 0.0
        now_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = (
            f"[{now_text}] {message} | 总任务: {self.total} | "
            f"已完成: {self.completed} | 剩余: {remaining_tasks} | "
            f"已耗时: {format_hms(elapsed)} | 预计剩余: {format_hms(eta)}"
        )
        print(line, flush=True)
        self.lines.append(line)

    def done(self, message):
        self.completed = min(self.total, self.completed + 1)
        self.emit(message)

    def finish(self, message="全部任务完成"):
        self.completed = self.total
        elapsed = time.perf_counter() - self.start_clock
        finish_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.emit(f"{message}；结束时间: {finish_time}；总耗时: {format_hms(elapsed)}")


def timestamp_string():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def unique_path(path):
    """确保不覆盖旧文件；正常情况下微秒时间戳已足够唯一。"""
    path = Path(path)
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    counter = 1
    while True:
        candidate = path.with_name(f"{stem}_{counter:03d}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def to_builtin(obj):
    """递归转换 NumPy/Python 对象；复数保留实部、虚部和模长，不丢失稳定性信息。"""
    # ndarray.tolist() 可能产生嵌套 complex，因此必须继续递归转换。
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())

    # Python 与 NumPy 复数统一保存为结构化字典。
    if isinstance(obj, (complex, np.complexfloating)):
        z = complex(obj)
        return {
            "__type__": "complex",
            "real": float(z.real),
            "imag": float(z.imag),
            "abs": float(abs(z)),
        }

    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        # JSON 标准不支持 NaN/Infinity；用 null 表示非有限值，避免生成非标准 JSON。
        return value if np.isfinite(value) else None

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)

    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]

    return obj


def write_csv_once(path, rows):
    """将内存中的记录一次性写入 CSV，避免逐行频繁磁盘 I/O。"""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_check(checks, name, passed, value=None, threshold=None, note=""):
    checks.append({
        "name": str(name),
        "passed": bool(passed),
        "value": to_builtin(value),
        "threshold": to_builtin(threshold),
        "note": str(note),
    })


# =============================================================================
# 3. 模型核心函数（所有实验统一调用）
# =============================================================================


def phi(P, p=PARAMS):
    """饱和风险函数 phi(P)=P/(K_P+P)。"""
    P = np.asarray(P, dtype=float)
    return P / (p["KP"] + P)


def phi_prime(P, p=PARAMS):
    """风险函数导数 phi'(P)=K_P/(K_P+P)^2。"""
    P = np.asarray(P, dtype=float)
    return p["KP"] / (p["KP"] + P) ** 2


def route_risk(P, p=PARAMS):
    """返回 (Theta_12, Theta_21)。"""
    ph = phi(P, p)
    w = p["omega"]
    return np.array([
        w * ph[0] + (1.0 - w) * ph[1],
        w * ph[1] + (1.0 - w) * ph[0],
    ], dtype=float)


def residence_matrix_from_mobility(a, b):
    """Residence-time matrix；每一行对应一个居民斑块，行和为 1。"""
    return np.array([[1.0 - a, a], [b, 1.0 - b]], dtype=float)


def derive_state_quantities(Y, p=PARAMS):
    """从六维状态计算风险、出行减少、通勤比例、Pi、在场人口、xbar 和 lambda。"""
    Y = np.asarray(Y, dtype=float)
    x = Y[:2]
    P = Y[2:4]
    F = Y[4:6]

    theta = route_risk(P, p)
    reduction = p["eta"] * (1.0 - F) * theta
    commute = p["q"] * (1.0 - reduction)  # commute[0]=pi12, commute[1]=pi21
    a, b = commute
    Pi = residence_matrix_from_mobility(a, b)

    present_population = Pi.T @ p["N"]
    infectious_present = Pi.T @ (p["N"] * x)
    xbar = infectious_present / present_population
    lam = Pi @ (p["beta"] * xbar)

    return {
        "theta": theta,
        "reduction": reduction,
        "commute": commute,
        "Pi": Pi,
        "present_population": present_population,
        "infectious_present": infectious_present,
        "xbar": xbar,
        "lambda": lam,
    }


def model_rhs(t, Y, p=PARAMS):
    """完整六维 ODE，状态顺序 X=(x1,x2,P1,P2,F1,F2)。"""
    Y = np.asarray(Y, dtype=float)
    x = Y[:2]
    P = Y[2:4]
    F = Y[4:6]
    d = derive_state_quantities(Y, p)

    dx = (1.0 - x) * d["lambda"] - p["gamma"] * x
    # 关键：风险感知由地理有效感染率 xbar 驱动，而不是居民感染率 x。
    dP = p["sigma"] * (d["xbar"] - P)
    dF = p["alpha"] * d["reduction"] - p["delta"] * F
    return np.concatenate((dx, dP, dF))


# =============================================================================
# 4. DFE 与基本再生数（作为模型回归检查，不执行实验1参数扫描）
# =============================================================================


def disease_free_matrices(p=PARAMS):
    """按论文第3.2节构造 Pi0、B、A、K 和 R0。"""
    q = p["q"]
    Pi0 = residence_matrix_from_mobility(q[0], q[1])
    n0 = Pi0.T @ p["N"]
    B0 = np.diag(1.0 / n0) @ Pi0.T @ np.diag(p["N"])
    A0 = Pi0 @ np.diag(p["beta"]) @ B0
    K0 = A0 @ np.diag(1.0 / p["gamma"])
    R0 = float(np.max(np.abs(np.linalg.eigvals(K0))))

    G0 = np.array([
        [p["omega"], 1.0 - p["omega"]],
        [1.0 - p["omega"], p["omega"]],
    ]) / p["KP"]

    J_expected = np.zeros((6, 6), dtype=float)
    J_expected[:2, :2] = A0 - np.diag(p["gamma"])
    J_expected[2:4, :2] = np.diag(p["sigma"]) @ B0
    J_expected[2:4, 2:4] = -np.diag(p["sigma"])
    J_expected[4:6, 2:4] = np.diag(p["alpha"] * p["eta"]) @ G0
    J_expected[4:6, 4:6] = -np.diag(p["delta"])

    return {
        "Pi0": Pi0,
        "n0": n0,
        "B0": B0,
        "A0": A0,
        "K0": K0,
        "R0": R0,
        "G0": G0,
        "J_expected": J_expected,
    }


# =============================================================================
# 5. 平衡点内层移动固定点（只用于平衡点约化，不用于瞬态 ODE）
# =============================================================================


def mobility_lower_bounds(p=PARAMS):
    """计算 Q=[a_lower,q1]x[b_lower,q2] 的下界。"""
    theta_max = 1.0 / (p["KP"] + 1.0)
    den = p["delta"] + p["alpha"] * p["eta"] * theta_max
    lower = p["q"] * (1.0 - p["eta"] * p["delta"] * theta_max / den)
    return lower


def equilibrium_mobility_function(theta, p=PARAMS):
    """m_i(theta)=q_i[1-eta_i delta_i theta/(delta_i+alpha_i eta_i theta)]。"""
    theta = np.asarray(theta, dtype=float)
    den = p["delta"] + p["alpha"] * p["eta"] * theta
    return p["q"] * (1.0 - p["eta"] * p["delta"] * theta / den)


def equilibrium_mobility_derivative(theta, p=PARAMS):
    """m_i'(theta)=-q_i eta_i delta_i^2/(delta_i+alpha_i eta_i theta)^2。"""
    theta = np.asarray(theta, dtype=float)
    den = p["delta"] + p["alpha"] * p["eta"] * theta
    return -p["q"] * p["eta"] * p["delta"] ** 2 / den ** 2


def effective_prevalence_from_xy(x, y, p=PARAMS):
    """给定居民感染率 x 和平衡通勤比例 y=(a,b)，计算地理有效感染率 xbar。"""
    x = np.asarray(x, dtype=float)
    a, b = np.asarray(y, dtype=float)
    N1, N2 = p["N"]
    D1 = (1.0 - a) * N1 + b * N2
    D2 = a * N1 + (1.0 - b) * N2
    xbar = np.array([
        ((1.0 - a) * N1 * x[0] + b * N2 * x[1]) / D1,
        (a * N1 * x[0] + (1.0 - b) * N2 * x[1]) / D2,
    ])
    return xbar, np.array([D1, D2])


def mobility_fixed_point_map(y, x, p=PARAMS):
    """T(y;x)：给定居民感染率 x，返回新的平衡通勤比例。"""
    xbar, _ = effective_prevalence_from_xy(x, y, p)
    theta = route_risk(xbar, p)  # 平衡关系 P*=xbar*
    return equilibrium_mobility_function(theta, p)


def contraction_constant(p=PARAMS):
    """按论文式(63)-(64)计算一致收缩上界 L。"""
    lower = mobility_lower_bounds(p)
    a_lower, b_lower = lower
    N1, N2 = p["N"]
    q1, q2 = p["q"]
    C1 = (N2 / N1) * (q2 + 1.0 - a_lower) / (1.0 - q1) ** 2
    C2 = (N1 / N2) * (1.0 - b_lower + q1) / (1.0 - q2) ** 2
    w, KP = p["omega"], p["KP"]
    L1 = q1 * p["eta"][0] / KP * (w * C1 + (1.0 - w) * C2)
    L2 = q2 * p["eta"][1] / KP * ((1.0 - w) * C1 + w * C2)
    return {
        "a_lower": float(a_lower),
        "b_lower": float(b_lower),
        "C1": float(C1),
        "C2": float(C2),
        "L1": float(L1),
        "L2": float(L2),
        "L": float(max(L1, L2)),
    }


def solve_mobility_fixed_point(x, p=PARAMS, tol=INNER_FP_TOL, max_iter=INNER_FP_MAX_ITER, keep_history=False):
    """Picard 迭代求解平衡内层固定点；返回 y、迭代次数、残差和可选收敛历史。"""
    lower = mobility_lower_bounds(p)
    y = 0.5 * (lower + p["q"])
    history = []
    residual = np.inf
    converged = False
    for iteration in range(1, max_iter + 1):
        y_new = mobility_fixed_point_map(y, x, p)
        residual = float(np.linalg.norm(y_new - y, ord=np.inf))
        if keep_history:
            history.append(residual)
        y = y_new
        if residual < tol:
            converged = True
            break
    if keep_history:
        return y, iteration, residual, converged, np.asarray(history, dtype=float)
    return y, iteration, residual, converged


# =============================================================================
# 6. 内层固定点解析导数与约化平衡方程 Jacobian（论文 Appendix C）
# =============================================================================


def xbar_partials_fixed_y(x, y, p=PARAMS):
    """计算 X_x=partial(xbar)/partial(x) 与 X_y=partial(xbar)/partial(a,b)。"""
    x = np.asarray(x, dtype=float)
    a, b = np.asarray(y, dtype=float)
    Pi = residence_matrix_from_mobility(a, b)
    n = Pi.T @ p["N"]
    Xx = np.diag(1.0 / n) @ Pi.T @ np.diag(p["N"])
    xbar, _ = effective_prevalence_from_xy(x, y, p)

    dPi_da = np.array([[-1.0, 1.0], [0.0, 0.0]])
    dPi_db = np.array([[0.0, 0.0], [1.0, -1.0]])
    Xy = np.zeros((2, 2), dtype=float)
    for k, dPi in enumerate((dPi_da, dPi_db)):
        dn = dPi.T @ p["N"]
        numerator_derivative = dPi.T @ (p["N"] * x)
        Xy[:, k] = (numerator_derivative - dn * xbar) / n
    return Xx, Xy


def route_risk_gradient_wrt_xbar(xbar, p=PARAMS):
    """W=d(Theta12,Theta21)/d(xbar1,xbar2)。"""
    dph = phi_prime(xbar, p)
    w = p["omega"]
    return np.array([
        [w * dph[0], (1.0 - w) * dph[1]],
        [(1.0 - w) * dph[0], w * dph[1]],
    ])


def inner_fixed_point_partials(x, y, p=PARAMS):
    """解析计算 T_x 和 T_y，供隐函数导数与有限差分交叉验证。"""
    xbar, _ = effective_prevalence_from_xy(x, y, p)
    theta = route_risk(xbar, p)
    Mprime = np.diag(equilibrium_mobility_derivative(theta, p))
    Xx, Xy = xbar_partials_fixed_y(x, y, p)
    W = route_risk_gradient_wrt_xbar(xbar, p)
    Tx = Mprime @ W @ Xx
    Ty = Mprime @ W @ Xy
    return Tx, Ty, Xx, Xy, W


def reduced_equilibrium_quantities(x, p=PARAMS, fp_tol=INNER_FP_TOL):
    """给定 x，求解内层固定点并返回 lambda(x)、H(x) 和完整解析 J_H。"""
    x = np.asarray(x, dtype=float)
    y, iterations, fp_residual, fp_converged = solve_mobility_fixed_point(
        x, p, tol=fp_tol, max_iter=INNER_FP_MAX_ITER
    )
    xbar, _ = effective_prevalence_from_xy(x, y, p)
    Pi = residence_matrix_from_mobility(y[0], y[1])
    lam = Pi @ (p["beta"] * xbar)
    H = p["gamma"] * x - (1.0 - x) * lam

    Tx, Ty, Xx, Xy, _ = inner_fixed_point_partials(x, y, p)
    implicit_factor = np.linalg.solve(np.eye(2) - Ty, Tx)
    Cy = np.diag([
        p["beta"][1] * xbar[1] - p["beta"][0] * xbar[0],
        p["beta"][0] * xbar[0] - p["beta"][1] * xbar[1],
    ])
    Dlambda = Pi @ np.diag(p["beta"]) @ (Xx + Xy @ implicit_factor) + Cy @ implicit_factor
    JH = np.diag(p["gamma"] + lam) - np.diag(1.0 - x) @ Dlambda

    return {
        "x": x,
        "y": y,
        "xbar": xbar,
        "lambda": lam,
        "H": H,
        "JH": JH,
        "Tx": Tx,
        "Ty": Ty,
        "iterations": iterations,
        "fp_residual": fp_residual,
        "fp_converged": fp_converged,
    }


def solve_positive_endemic_equilibrium(p=PARAMS, root_tol=ROOT_TOL_TIGHT):
    """多起点求解二维约化平衡方程，只接受严格正且残差合格的根。"""
    candidates = []
    for start in ROOT_STARTS:
        result = root(
            lambda xx: reduced_equilibrium_quantities(xx, p)["H"],
            np.asarray(start, dtype=float),
            method="hybr",
            options={"xtol": root_tol, "maxfev": ROOT_MAX_NFEV},
        )
        x_candidate = np.asarray(result.x, dtype=float)
        if np.all(np.isfinite(x_candidate)):
            H_candidate = reduced_equilibrium_quantities(x_candidate, p)["H"]
            residual = float(np.linalg.norm(H_candidate, ord=np.inf))
            positive = bool(np.all(x_candidate > POSITIVE_ROOT_MIN) and np.all(x_candidate < 1.0))
            candidates.append({
                "x": x_candidate,
                "residual": residual,
                "positive": positive,
                "success": bool(result.success),
                "message": str(result.message),
                "start": list(start),
            })
    valid = [c for c in candidates if c["positive"] and c["residual"] < EQUILIBRIUM_RESIDUAL_TOL]
    if not valid:
        raise RuntimeError(
            "未能从预设多起点中找到残差合格的严格正地方病平衡点。候选结果："
            + json.dumps(to_builtin(candidates), ensure_ascii=False)
        )
    valid.sort(key=lambda c: c["residual"])
    best = valid[0]
    return best["x"], candidates


def reconstruct_full_equilibrium(x, p=PARAMS):
    """由二维约化平衡感染率重构 P*=xbar*、F* 和六维平衡状态。"""
    reduced = reduced_equilibrium_quantities(x, p)
    xbar = reduced["xbar"]
    y = reduced["y"]
    theta = route_risk(xbar, p)
    F = p["alpha"] * p["eta"] * theta / (p["delta"] + p["alpha"] * p["eta"] * theta)
    Ystar = np.concatenate((np.asarray(x, dtype=float), xbar, F))
    return Ystar, reduced


# =============================================================================
# 7. 完整六维 ODE 解析 Jacobian（论文 Appendix D）
# =============================================================================


def full_ode_jacobian(Y, p=PARAMS):
    """完整六维 ODE 的解析 Jacobian，显式计入 xbar 对 P、F 的依赖。"""
    Y = np.asarray(Y, dtype=float)
    x = Y[:2]
    P = Y[2:4]
    F = Y[4:6]
    d = derive_state_quantities(Y, p)

    theta = d["theta"]
    xbar = d["xbar"]
    lam = d["lambda"]
    Pi = d["Pi"]
    n = d["present_population"]

    Xx = np.diag(1.0 / n) @ Pi.T @ np.diag(p["N"])
    W = np.array([
        [p["omega"] * phi_prime(P, p)[0], (1.0 - p["omega"]) * phi_prime(P, p)[1]],
        [(1.0 - p["omega"]) * phi_prime(P, p)[0], p["omega"] * phi_prime(P, p)[1]],
    ])

    da_dP = -p["q"][0] * p["eta"][0] * (1.0 - F[0]) * W[0, :]
    db_dP = -p["q"][1] * p["eta"][1] * (1.0 - F[1]) * W[1, :]
    da_dF1 = p["q"][0] * p["eta"][0] * theta[0]
    db_dF2 = p["q"][1] * p["eta"][1] * theta[1]

    XP = np.zeros((2, 2), dtype=float)
    XF = np.zeros((2, 2), dtype=float)
    LambdaP = np.zeros((2, 2), dtype=float)
    LambdaF = np.zeros((2, 2), dtype=float)

    for k in range(2):
        da = da_dP[k]
        db = db_dP[k]
        dPi = np.array([[-da, da], [db, -db]], dtype=float)
        dn = dPi.T @ p["N"]
        dxbar = (dPi.T @ (p["N"] * x) - dn * xbar) / n
        XP[:, k] = dxbar
        LambdaP[:, k] = dPi @ (p["beta"] * xbar) + Pi @ (p["beta"] * dxbar)

    for k in range(2):
        da = da_dF1 if k == 0 else 0.0
        db = db_dF2 if k == 1 else 0.0
        dPi = np.array([[-da, da], [db, -db]], dtype=float)
        dn = dPi.T @ p["N"]
        dxbar = (dPi.T @ (p["N"] * x) - dn * xbar) / n
        XF[:, k] = dxbar
        LambdaF[:, k] = dPi @ (p["beta"] * xbar) + Pi @ (p["beta"] * dxbar)

    LambdaX = Pi @ np.diag(p["beta"]) @ Xx

    J = np.zeros((6, 6), dtype=float)
    J[:2, :2] = np.diag(1.0 - x) @ LambdaX - np.diag(lam + p["gamma"])
    J[:2, 2:4] = np.diag(1.0 - x) @ LambdaP
    J[:2, 4:6] = np.diag(1.0 - x) @ LambdaF

    J[2:4, :2] = np.diag(p["sigma"]) @ Xx
    J[2:4, 2:4] = np.diag(p["sigma"]) @ (XP - np.eye(2))
    J[2:4, 4:6] = np.diag(p["sigma"]) @ XF

    J[4:6, 2:4] = np.diag(p["alpha"] * p["eta"] * (1.0 - F)) @ W
    J[4:6, 4:6] = -np.diag(p["delta"] + p["alpha"] * p["eta"] * theta)
    return J


def finite_difference_jacobian(fun, point, step=FD_STEP):
    """中心有限差分 Jacobian。"""
    point = np.asarray(point, dtype=float)
    f0 = np.asarray(fun(point), dtype=float)
    J = np.zeros((f0.size, point.size), dtype=float)
    for j in range(point.size):
        h = step * max(1.0, abs(point[j]))
        delta = np.zeros_like(point)
        delta[j] = h
        J[:, j] = (np.asarray(fun(point + delta)) - np.asarray(fun(point - delta))) / (2.0 * h)
    return J


def relative_matrix_error(A, B):
    """提供稳定的归一化最大误差，避免接近零元素导致相对误差爆炸。"""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    scale = np.maximum(1.0, np.maximum(np.abs(A), np.abs(B)))
    return float(np.max(np.abs(A - B) / scale))


# =============================================================================
# 8. ODE 独立轨迹任务（可多进程并行）
# =============================================================================


def simulate_case_worker(payload):
    """独立 ODE 轨迹任务；函数位于模块顶层以兼容 Windows spawn。"""
    case_id = payload["case_id"]
    y0 = np.asarray(payload["y0"], dtype=float)
    p = payload["params"]
    t_eval = np.asarray(payload["t_eval"], dtype=float)
    rtol = payload["rtol"]
    atol = payload["atol"]

    if threadpool_limits is not None and LIMIT_BLAS_THREADS:
        threadpool_limits(limits=1)

    sol = solve_ivp(
        lambda t, y: model_rhs(t, y, p),
        (float(t_eval[0]), float(t_eval[-1])),
        y0,
        method=ODE_METHOD,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"ODE case {case_id} 求解失败：{sol.message}")

    # 在内存中一次性构造轨迹派生量，最终统一写 CSV。
    derived = {
        "xbar1": np.empty(sol.t.size),
        "xbar2": np.empty(sol.t.size),
        "pi12": np.empty(sol.t.size),
        "pi21": np.empty(sol.t.size),
        "n1": np.empty(sol.t.size),
        "n2": np.empty(sol.t.size),
        "row_sum_1": np.empty(sol.t.size),
        "row_sum_2": np.empty(sol.t.size),
    }
    for k in range(sol.t.size):
        d = derive_state_quantities(sol.y[:, k], p)
        derived["xbar1"][k], derived["xbar2"][k] = d["xbar"]
        derived["pi12"][k], derived["pi21"][k] = d["commute"]
        derived["n1"][k], derived["n2"][k] = d["present_population"]
        derived["row_sum_1"][k], derived["row_sum_2"][k] = np.sum(d["Pi"], axis=1)

    min_state = float(np.min(sol.y))
    max_state = float(np.max(sol.y))
    min_xbar = float(min(np.min(derived["xbar1"]), np.min(derived["xbar2"])))
    max_xbar = float(max(np.max(derived["xbar1"]), np.max(derived["xbar2"])))
    min_n = float(min(np.min(derived["n1"]), np.min(derived["n2"])))
    max_row_error = float(max(
        np.max(np.abs(derived["row_sum_1"] - 1.0)),
        np.max(np.abs(derived["row_sum_2"] - 1.0)),
    ))
    feasible = bool(
        min_state >= -ODE_BOUND_TOL
        and max_state <= 1.0 + ODE_BOUND_TOL
        and min_xbar >= -ODE_BOUND_TOL
        and max_xbar <= 1.0 + ODE_BOUND_TOL
        and min_n > 0.0
        and max_row_error < IDENTITY_TOL
    )

    return {
        "case_id": int(case_id),
        "t": sol.t,
        "Y": sol.y,
        "derived": derived,
        "success": bool(sol.success),
        "feasible": feasible,
        "min_state": min_state,
        "max_state": max_state,
        "min_xbar": min_xbar,
        "max_xbar": max_xbar,
        "min_present_population": min_n,
        "max_row_sum_error": max_row_error,
        "message": str(sol.message),
    }


# =============================================================================
# 9. 参数与报告文件
# =============================================================================


def parameter_record_text(result_dir, stamp):
    """可复现参数记录。"""
    lines = [
        "Basic Model Validation Module - Parameter Record",
        f"Script name: {SCRIPT_NAME}",
        f"Timestamp: {stamp}",
        f"Result directory: {result_dir}",
        "",
        "[Model parameters]",
    ]
    for key, value in PARAMS.items():
        lines.append(f"{key} = {np.asarray(value).tolist() if isinstance(value, np.ndarray) else value}")
    lines += [
        "",
        "[ODE settings]",
        f"method = {ODE_METHOD}",
        f"t_end = {ODE_T_END}",
        f"n_output = {ODE_N_OUTPUT}",
        f"rtol = {ODE_RTOL}",
        f"atol = {ODE_ATOL}",
        "",
        "[Fixed-point and root settings]",
        f"inner_fp_tol = {INNER_FP_TOL}",
        f"inner_fp_max_iter = {INNER_FP_MAX_ITER}",
        f"root_tol_coarse = {ROOT_TOL_COARSE}",
        f"root_tol_tight = {ROOT_TOL_TIGHT}",
        f"root_max_nfev = {ROOT_MAX_NFEV}",
        f"positive_root_min = {POSITIVE_ROOT_MIN}",
        f"root_starts = {ROOT_STARTS}",
        "",
        "[Jacobian validation settings]",
        f"fd_step = {FD_STEP}",
        f"jacobian_abs_tol = {JACOBIAN_ABS_TOL}",
        f"reduced_jac_abs_tol = {REDUCED_JAC_ABS_TOL}",
        "",
        "[Hardware and software]",
        f"platform = {platform.platform()}",
        f"python = {sys.version}",
        f"numpy = {np.__version__}",
        f"scipy = {scipy.__version__}",
        f"matplotlib = {matplotlib.__version__}",
        f"cpu_count = {os.cpu_count()}",
        f"parallel_enabled = {ENABLE_PARALLEL}",
        f"max_workers = {MAX_WORKERS}",
        "",
        "Note: Baseline parameters are working values from the 2026-12-01 numerical plan and should be cross-checked against the final manuscript parameter table.",
    ]
    return "\n".join(lines) + "\n"


def build_model_report(checks, metrics, start_time, end_time, elapsed):
    """生成便于人工检查的模型验证报告。"""
    lines = [
        "基础模型程序验证报告 / Basic Model Validation Report",
        "=" * 88,
        f"开始时间: {start_time}",
        f"结束时间: {end_time}",
        f"总耗时: {format_hms(elapsed)}",
        f"脚本名称: {SCRIPT_NAME}",
        "",
        "一、核心基准结果（数值按完整精度计算；展示时保留三位小数）",
    ]
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            lines.append(f"{key}: {float(value):.12g}  (display: {float(value):.3f})")
        else:
            lines.append(f"{key}: {value}")
    lines += ["", "二、单元测试结果"]
    for i, c in enumerate(checks, 1):
        status = "PASS" if c["passed"] else "FAIL"
        lines.append(f"{i:02d}. [{status}] {c['name']}")
        if c["value"] is not None:
            lines.append(f"    value = {c['value']}")
        if c["threshold"] is not None:
            lines.append(f"    threshold = {c['threshold']}")
        if c["note"]:
            lines.append(f"    note = {c['note']}")
    passed = sum(1 for c in checks if c["passed"])
    lines += [
        "",
        f"测试通过: {passed}/{len(checks)}",
        f"总体状态: {'ALL PASS' if passed == len(checks) else 'CHECK FAILED ITEMS'}",
        "",
        "三、模型实现约定",
        "1. 瞬态模型使用完整六维 ODE，状态顺序为 (x1,x2,P1,P2,F1,F2)。",
        "2. x 是居民感染率；xbar 是地理区域内所有在场人员的有效感染率。",
        "3. 风险感知方程采用 P_dot = D_sigma * (xbar - P)。",
        "4. 平衡点内层固定点只在平衡约化中求解，不插入瞬态 ODE。",
        "5. 所有 2x2 和 6x6 小矩阵使用 dense arrays；本模块不需要稀疏矩阵或硬盘分段缓存。",
        "6. CSV/JSON/报告在内存中集中整理后一次性写入，避免频繁磁盘 I/O。",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# 10. 绘图：一张 2x2 基础诊断图，固定 7.2 x 4.8 英寸
# =============================================================================


def create_diagnostic_figure(path_base, trajectory, fp_history, jac_analytic, jac_fd):
    if not SAVE_FIGURES:
        return []

    # 优先使用 Times New Roman；若运行机器未安装该字体，则仅在该机器上回退到衬线字体，避免大量 findfont 警告。
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        selected_font = "Times New Roman"
    except Exception:
        selected_font = "DejaVu Serif"
        print("[Font notice] 当前运行环境未检测到 Times New Roman，诊断图临时使用 DejaVu Serif；Windows 安装 Times New Roman 后会自动使用指定字体。", flush=True)

    plt.rcParams.update({
        "font.family": selected_font,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE_SINGLE, constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()

    t = trajectory["t"]
    Y = trajectory["Y"]
    der = trajectory["derived"]
    ax1.plot(t, Y[0], label=r"$x_1$")
    ax1.plot(t, Y[1], label=r"$x_2$")
    ax1.plot(t, der["xbar1"], "--", label=r"$\bar{x}_1$")
    ax1.plot(t, der["xbar2"], "--", label=r"$\bar{x}_2$")
    ax1.set_title("A. Resident and Effective Prevalence")
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Prevalence")
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(ncol=2, frameon=False)

    ax2.plot(t, der["pi12"], label=r"$\pi_{12}$")
    ax2.plot(t, der["pi21"], label=r"$\pi_{21}$")
    ax2.set_title("B. Inter-patch Commuting Fractions")
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Commuting fraction")
    ax2.set_ylim(0.0, max(Q1, Q2) * 1.12)
    ax2.legend(frameon=False)

    fp_history = np.maximum(np.asarray(fp_history, dtype=float), 1.0e-18)
    ax3.plot(np.arange(1, fp_history.size + 1), np.log10(fp_history))
    ax3.set_title("C. Inner Fixed-point Convergence")
    ax3.set_xlabel("Picard iteration")
    ax3.set_ylabel(r"$\log_{10}$ fixed-point residual")

    ax4.scatter(jac_fd.ravel(), jac_analytic.ravel(), s=12, alpha=1.0)
    lower = float(min(np.min(jac_fd), np.min(jac_analytic)))
    upper = float(max(np.max(jac_fd), np.max(jac_analytic)))
    span = max(upper - lower, 1.0e-8)
    ax4.plot([lower - 0.05 * span, upper + 0.05 * span],
             [lower - 0.05 * span, upper + 0.05 * span], "k--", linewidth=0.8)
    ax4.set_title("D. Analytic vs. Finite-difference Jacobian")
    ax4.set_xlabel("Finite-difference entries")
    ax4.set_ylabel("Analytic entries")

    for ax in axes.ravel():
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.grid(True, alpha=1.0, linewidth=0.35)

    fig.suptitle("Basic Model Validation Diagnostics", fontsize=9.5)
    saved = []
    for ext in ("png", "eps", "pdf"):
        path = path_base.with_suffix("." + ext)
        if ext == "eps":
            # EPS 不支持真正的透明通道，因此使用白底矢量 EPS；PNG/PDF 保留透明背景。
            fig.savefig(path, dpi=FIGURE_DPI, transparent=False, facecolor="white", format=ext)
        else:
            # 不使用 bbox_inches='tight'，确保最终画布严格保持 7.2 x 4.8 英寸。
            fig.savefig(path, dpi=FIGURE_DPI, transparent=True, format=ext)
        saved.append(str(path))
    plt.close(fig)
    return saved


# =============================================================================
# 11. 主程序：分段验证、集中输出、清理临时对象
# =============================================================================


def main():
    script_dir = Path(__file__).resolve().parent
    result_dir = script_dir / RESULT_ROOT_NAME / SCRIPT_NAME
    result_dir.mkdir(parents=True, exist_ok=True)
    stamp = timestamp_string()

    # 本模块任务按独立单元计数，便于实时估计剩余时间。
    n_fp = 12
    n_ode = 2 + N_RANDOM_FEASIBILITY_CASES
    n_full_jac = 3
    total_tasks = 1 + 1 + n_fp + n_ode + n_full_jac + 1 + 1 + 2 + 1
    progress = ProgressReporter(total_tasks)
    start_dt_text = progress.start_datetime.strftime("%Y-%m-%d %H:%M:%S")
    checks = []
    feasibility_rows = []
    fixed_point_rows = []
    jacobian_rows = []
    trajectory_results = []
    metrics = {}

    try:
        # Task 1: 检查参数约束并记录运行环境。
        parameter_constraints = bool(
            np.all(PARAMS["N"] > 0.0)
            and np.all(PARAMS["beta"] > 0.0)
            and np.all(PARAMS["gamma"] > 0.0)
            and np.all(PARAMS["sigma"] > 0.0)
            and np.all(PARAMS["alpha"] >= 0.0)
            and np.all(PARAMS["delta"] > 0.0)
            and np.all((PARAMS["q"] > 0.0) & (PARAMS["q"] < 1.0))
            and np.all((PARAMS["eta"] >= 0.0) & (PARAMS["eta"] <= 1.0))
            and 0.0 <= PARAMS["omega"] <= 1.0
            and PARAMS["KP"] > 0.0
        )
        add_check(checks, "Model parameter restrictions", parameter_constraints,
                  value=parameter_constraints, threshold="All parameter constraints in manuscript Eq. (18)")
        if not parameter_constraints:
            raise ValueError("模型参数不满足论文第2.5节的约束条件，请先检查参数区。")
        progress.done("Task 1/9：参数约束检查完成")

        # Task 2: DFE、R0、代数结构和行为参数不变性。
        dfe = disease_free_matrices(PARAMS)
        J0_analytic = full_ode_jacobian(np.zeros(6), PARAMS)
        dfe_jac_error = float(np.max(np.abs(J0_analytic - dfe["J_expected"])))
        add_check(checks, "DFE Jacobian agrees with the block formula", dfe_jac_error < IDENTITY_TOL,
                  value=dfe_jac_error, threshold=IDENTITY_TOL)

        # 改变行为参数但保持 N、beta、gamma、q 不变，R0 必须不变。
        behavior_variants = []
        rng = np.random.default_rng(RANDOM_SEED)
        for k in range(5):
            p_variant = {key: (value.copy() if isinstance(value, np.ndarray) else value)
                         for key, value in PARAMS.items()}
            p_variant["alpha"] = rng.uniform(0.0, 0.8, 2)
            p_variant["delta"] = rng.uniform(0.03, 0.3, 2)
            p_variant["eta"] = rng.uniform(0.0, 1.0, 2)
            p_variant["sigma"] = rng.uniform(0.05, 1.0, 2)
            p_variant["omega"] = float(rng.uniform(0.0, 1.0))
            p_variant["KP"] = float(rng.uniform(0.05, 1.0))
            behavior_variants.append(disease_free_matrices(p_variant)["R0"])
        behavior_R0_error = float(np.max(np.abs(np.asarray(behavior_variants) - dfe["R0"])))
        add_check(checks, "R0 is invariant to behavioral-parameter changes", behavior_R0_error < IDENTITY_TOL,
                  value=behavior_R0_error, threshold=IDENTITY_TOL)
        metrics.update({
            "R0_baseline": dfe["R0"],
            "DFE_infected_block_spectral_abscissa": float(np.max(np.real(np.linalg.eigvals(dfe["A0"] - np.diag(PARAMS["gamma"]))))),
            "DFE_Jacobian_max_abs_error": dfe_jac_error,
            "behavior_parameter_R0_max_change": behavior_R0_error,
            "A0": dfe["A0"],
            "B0": dfe["B0"],
            "DFE_eigenvalues": np.linalg.eigvals(J0_analytic),
        })
        progress.done("Task 2/9：DFE、R0 与行为参数不变性检查完成")

        # Task 3: 代数结构随机检查（Residence-time matrix、人口、xbar、通勤约束）。
        n_random_states = 1000
        random_states = rng.uniform(0.0, 1.0, size=(n_random_states, 6))
        max_row_error = 0.0
        min_commute_gap = np.inf
        min_present_population = np.inf
        min_xbar = np.inf
        max_xbar = -np.inf
        min_weighted_gap = np.inf
        min_reduction = np.inf
        max_reduction = -np.inf
        for Y in random_states:
            d = derive_state_quantities(Y, PARAMS)
            Pi = d["Pi"]
            max_row_error = max(max_row_error, float(np.max(np.abs(np.sum(Pi, axis=1) - 1.0))))
            theoretical_lower = PARAMS["q"] * PARAMS["KP"] / (PARAMS["KP"] + 1.0)
            min_commute_gap = min(min_commute_gap, float(np.min(d["commute"] - theoretical_lower)))
            min_commute_gap = min(min_commute_gap, float(np.min(PARAMS["q"] - d["commute"])))
            min_present_population = min(min_present_population, float(np.min(d["present_population"])))
            min_xbar = min(min_xbar, float(np.min(d["xbar"])))
            max_xbar = max(max_xbar, float(np.max(d["xbar"])))
            gap = np.minimum(d["xbar"] - np.min(Y[:2]), np.max(Y[:2]) - d["xbar"])
            min_weighted_gap = min(min_weighted_gap, float(np.min(gap)))
            min_reduction = min(min_reduction, float(np.min(d["reduction"])))
            max_reduction = max(max_reduction, float(np.max(d["reduction"])))

        add_check(checks, "Residence-time matrix rows sum to one", max_row_error < IDENTITY_TOL,
                  value=max_row_error, threshold=IDENTITY_TOL)
        add_check(checks, "Commuting fractions satisfy theoretical bounds", min_commute_gap > -IDENTITY_TOL,
                  value=min_commute_gap, threshold=f"> {-IDENTITY_TOL}")
        add_check(checks, "Population present in each geographical patch is positive", min_present_population > 0.0,
                  value=min_present_population, threshold="> 0")
        add_check(checks, "Effective prevalence lies in [0,1]", min_xbar >= -IDENTITY_TOL and max_xbar <= 1.0 + IDENTITY_TOL,
                  value=[min_xbar, max_xbar], threshold="[0,1]")
        add_check(checks, "Effective prevalence is a weighted average of resident prevalences", min_weighted_gap > -IDENTITY_TOL,
                  value=min_weighted_gap, threshold=f"> {-IDENTITY_TOL}")
        add_check(checks, "Mobility reduction remains in its admissible range", min_reduction >= -IDENTITY_TOL and max_reduction < 1.0,
                  value=[min_reduction, max_reduction], threshold="[0,1)")

        # 风险感知公式专项检查：构造 xbar 与 x 明显不同的状态。
        Y_probe = np.array([0.08, 0.62, 0.30, 0.18, 0.20, 0.35], dtype=float)
        d_probe = derive_state_quantities(Y_probe, PARAMS)
        rhs_probe = model_rhs(0.0, Y_probe, PARAMS)
        expected_Pdot = PARAMS["sigma"] * (d_probe["xbar"] - Y_probe[2:4])
        wrong_Pdot = PARAMS["sigma"] * (Y_probe[:2] - Y_probe[2:4])
        risk_formula_error = float(np.max(np.abs(rhs_probe[2:4] - expected_Pdot)))
        xbar_vs_x_separation = float(np.max(np.abs(d_probe["xbar"] - Y_probe[:2])))
        wrong_formula_separation = float(np.max(np.abs(expected_Pdot - wrong_Pdot)))
        add_check(checks, "Risk perception equation uses xbar rather than x", risk_formula_error < IDENTITY_TOL and wrong_formula_separation > 1.0e-5,
                  value={"correct_formula_error": risk_formula_error,
                         "max_abs_xbar_minus_x": xbar_vs_x_separation,
                         "correct_vs_wrong_formula_gap": wrong_formula_separation},
                  threshold={"correct_error": IDENTITY_TOL, "wrong_formula_gap_min": 1.0e-5})
        metrics.update({
            "random_state_count": n_random_states,
            "max_residence_row_sum_error": max_row_error,
            "min_commute_bound_gap": min_commute_gap,
            "min_present_population": min_present_population,
            "effective_prevalence_range_random_states": [min_xbar, max_xbar],
            "min_weighted_average_gap": min_weighted_gap,
            "mobility_reduction_range": [min_reduction, max_reduction],
            "risk_perception_formula_error": risk_formula_error,
            "xbar_x_separation_probe": xbar_vs_x_separation,
        })
        progress.done("Task 3/9：1000 组随机状态代数性质与风险感知公式检查完成")

        # Task 4: 内层移动固定点；包括四个角点和八个随机 x。
        fp_x_values = [
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([1.0, 0.0]),
        ] + [rng.uniform(0.0, 1.0, 2) for _ in range(n_fp - 4)]
        contraction = contraction_constant(PARAMS)
        fp_all_ok = True
        max_fp_residual = 0.0
        max_fp_iterations = 0
        first_fp_history = None
        for i, x_test in enumerate(fp_x_values):
            if i == 4:
                y, it, res, conv, hist = solve_mobility_fixed_point(x_test, PARAMS, keep_history=True)
                first_fp_history = hist
            else:
                y, it, res, conv = solve_mobility_fixed_point(x_test, PARAMS)
            xbar, D = effective_prevalence_from_xy(x_test, y, PARAMS)
            theta = route_risk(xbar, PARAMS)
            y_map = mobility_fixed_point_map(y, x_test, PARAMS)
            map_res = float(np.linalg.norm(y_map - y, ord=np.inf))
            lower = mobility_lower_bounds(PARAMS)
            inside_Q = bool(np.all(y >= lower - IDENTITY_TOL) and np.all(y <= PARAMS["q"] + IDENTITY_TOL))
            Tx, Ty, _, _, _ = inner_fixed_point_partials(x_test, y, PARAMS)
            Ty_norm = float(np.linalg.norm(Ty, ord=np.inf))
            fp_all_ok = fp_all_ok and conv and inside_Q and map_res < FP_RESIDUAL_TOL
            max_fp_residual = max(max_fp_residual, map_res)
            max_fp_iterations = max(max_fp_iterations, it)
            fixed_point_rows.append({
                "case_id": i,
                "x1": x_test[0], "x2": x_test[1],
                "a_pi12": y[0], "b_pi21": y[1],
                "xbar1": xbar[0], "xbar2": xbar[1],
                "theta12": theta[0], "theta21": theta[1],
                "D1_present": D[0], "D2_present": D[1],
                "fixed_point_residual": map_res,
                "iterations": it,
                "contraction_bound_L": contraction["L"],
                "local_Ty_inf_norm": Ty_norm,
                "inside_Q": inside_Q,
                "converged": conv,
            })
            progress.done(f"Task 4/9：内层固定点测试 {i + 1}/{n_fp} 完成，残差={map_res:.3e}")

        add_check(checks, "Inner mobility fixed point converges in Q under L<1", fp_all_ok and contraction["L"] < 1.0,
                  value={"L": contraction["L"], "max_residual": max_fp_residual,
                         "max_iterations": max_fp_iterations},
                  threshold={"L": "<1", "residual": FP_RESIDUAL_TOL})
        add_check(checks, "Analytic contraction bound dominates sampled ||T_y||_infinity",
                  max(row["local_Ty_inf_norm"] for row in fixed_point_rows) <= contraction["L"] + 1.0e-10,
                  value=max(row["local_Ty_inf_norm"] for row in fixed_point_rows), threshold=contraction["L"])
        metrics.update(contraction)
        metrics.update({
            "fixed_point_test_count": len(fixed_point_rows),
            "fixed_point_max_residual": max_fp_residual,
            "fixed_point_max_iterations": max_fp_iterations,
        })

        # Task 5: 完整 ODE 可行性轨迹。独立初值彼此无依赖，可并行。
        initial_conditions = [
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.04, 0.01, 0.0, 0.0, 0.0, 0.0]),
        ]
        initial_conditions += [rng.uniform(0.0, 1.0, 6) for _ in range(N_RANDOM_FEASIBILITY_CASES)]
        t_eval = np.linspace(0.0, ODE_T_END, ODE_N_OUTPUT)
        ode_payloads = [{
            "case_id": i,
            "y0": y0,
            "params": PARAMS,
            "t_eval": t_eval,
            "rtol": ODE_RTOL,
            "atol": ODE_ATOL,
        } for i, y0 in enumerate(initial_conditions)]

        if ENABLE_PARALLEL and len(ode_payloads) >= PARALLEL_MIN_JOBS:
            max_workers = max(1, min(MAX_WORKERS, os.cpu_count() or 1, len(ode_payloads)))
            try:
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
                    futures = [executor.submit(simulate_case_worker, payload) for payload in ode_payloads]
                    for future in as_completed(futures):
                        result = future.result()
                        trajectory_results.append(result)
                        progress.done(f"Task 5/9：ODE 独立轨迹 case {result['case_id']} 完成；可行={result['feasible']}")
            except Exception as parallel_error:
                progress.emit(f"并行 ODE 任务发生异常，改用串行回退：{parallel_error}")
                trajectory_results.clear()
                for payload in ode_payloads:
                    result = simulate_case_worker(payload)
                    trajectory_results.append(result)
                    progress.done(f"Task 5/9：串行回退 ODE case {result['case_id']} 完成；可行={result['feasible']}")
        else:
            for payload in ode_payloads:
                result = simulate_case_worker(payload)
                trajectory_results.append(result)
                progress.done(f"Task 5/9：ODE 轨迹 case {result['case_id']} 完成；可行={result['feasible']}")

        trajectory_results.sort(key=lambda item: item["case_id"])
        all_ode_feasible = all(item["success"] and item["feasible"] for item in trajectory_results)
        global_min_state = min(item["min_state"] for item in trajectory_results)
        global_max_state = max(item["max_state"] for item in trajectory_results)
        global_min_xbar = min(item["min_xbar"] for item in trajectory_results)
        global_max_xbar = max(item["max_xbar"] for item in trajectory_results)
        global_min_n = min(item["min_present_population"] for item in trajectory_results)
        global_max_row_error = max(item["max_row_sum_error"] for item in trajectory_results)

        for result in trajectory_results:
            for k, t in enumerate(result["t"]):
                Yk = result["Y"][:, k]
                dk = derive_state_quantities(Yk, PARAMS)
                feasibility_rows.append({
                    "case_id": result["case_id"], "time": t,
                    "x1": Yk[0], "x2": Yk[1], "P1": Yk[2], "P2": Yk[3], "F1": Yk[4], "F2": Yk[5],
                    "xbar1": dk["xbar"][0], "xbar2": dk["xbar"][1],
                    "pi12": dk["commute"][0], "pi21": dk["commute"][1],
                    "present_population_1": dk["present_population"][0],
                    "present_population_2": dk["present_population"][1],
                    "residence_row_sum_1": np.sum(dk["Pi"][0, :]),
                    "residence_row_sum_2": np.sum(dk["Pi"][1, :]),
                })
        add_check(checks, "Full six-dimensional ODE preserves biological feasibility", all_ode_feasible,
                  value={"min_state": global_min_state, "max_state": global_max_state,
                         "min_xbar": global_min_xbar, "max_xbar": global_max_xbar,
                         "min_present_population": global_min_n},
                  threshold={"state": f"[-{ODE_BOUND_TOL},1+{ODE_BOUND_TOL}]", "present_population": ">0"})
        global_min_fatigue = min(float(np.min(item["Y"][4:6, :])) for item in trajectory_results)
        global_max_fatigue = max(float(np.max(item["Y"][4:6, :])) for item in trajectory_results)
        fatigue_feasible = (global_min_fatigue >= -ODE_BOUND_TOL and
                            global_max_fatigue <= 1.0 + ODE_BOUND_TOL)
        add_check(checks, "Behavioral fatigue remains in [0,1]", fatigue_feasible,
                  value=[global_min_fatigue, global_max_fatigue], threshold="[0,1]")
        metrics.update({
            "ode_trajectory_count": len(trajectory_results),
            "ode_min_state": global_min_state,
            "ode_max_state": global_max_state,
            "ode_effective_prevalence_range": [global_min_xbar, global_max_xbar],
            "ode_fatigue_range": [global_min_fatigue, global_max_fatigue],
            "ode_min_present_population": global_min_n,
            "ode_max_residence_row_sum_error": global_max_row_error,
        })

        # Task 6: 完整六维解析 Jacobian 与中心有限差分对比（3 个内部状态）。
        jac_test_states = [
            np.array([0.24, 0.16, 0.32, 0.21, 0.17, 0.23]),
            np.array([0.61, 0.44, 0.52, 0.38, 0.41, 0.29]),
            np.array([0.08, 0.72, 0.18, 0.63, 0.06, 0.55]),
        ]
        max_full_jac_abs = 0.0
        max_full_jac_rel = 0.0
        representative_Ja = None
        representative_Jfd = None
        for i, Ytest in enumerate(jac_test_states):
            Ja = full_ode_jacobian(Ytest, PARAMS)
            Jfd = finite_difference_jacobian(lambda yy: model_rhs(0.0, yy, PARAMS), Ytest, FD_STEP)
            abs_error = np.abs(Ja - Jfd)
            max_full_jac_abs = max(max_full_jac_abs, float(np.max(abs_error)))
            max_full_jac_rel = max(max_full_jac_rel, relative_matrix_error(Ja, Jfd))
            if i == 0:
                representative_Ja, representative_Jfd = Ja.copy(), Jfd.copy()
            for row in range(6):
                for col in range(6):
                    jacobian_rows.append({
                        "test_id": i, "matrix_name": "full_6D_ODE_Jacobian",
                        "row": row, "column": col,
                        "analytic": Ja[row, col], "finite_difference": Jfd[row, col],
                        "abs_error": abs_error[row, col],
                        "scaled_relative_error": abs_error[row, col] / max(1.0, abs(Ja[row, col]), abs(Jfd[row, col])),
                    })
            progress.done(f"Task 6/9：完整六维 Jacobian 测试 {i + 1}/{n_full_jac} 完成；最大误差={np.max(abs_error):.3e}")
        add_check(checks, "Full six-dimensional analytic Jacobian agrees with central differences",
                  max_full_jac_abs < JACOBIAN_ABS_TOL,
                  value={"max_abs_error": max_full_jac_abs, "scaled_relative_error": max_full_jac_rel},
                  threshold=JACOBIAN_ABS_TOL)
        metrics.update({"full_jacobian_max_abs_error": max_full_jac_abs,
                        "full_jacobian_max_scaled_relative_error": max_full_jac_rel})

        # Task 7: T_x、T_y 与约化 J_H 的解析导数验证。
        x_deriv_test = np.array([0.34, 0.57])
        y_fp, _, _, _ = solve_mobility_fixed_point(x_deriv_test, PARAMS)
        Tx, Ty, _, _, _ = inner_fixed_point_partials(x_deriv_test, y_fp, PARAMS)
        Tx_fd = finite_difference_jacobian(lambda xx: mobility_fixed_point_map(y_fp, xx, PARAMS), x_deriv_test, FD_STEP)
        Ty_fd = finite_difference_jacobian(lambda yy: mobility_fixed_point_map(yy, x_deriv_test, PARAMS), y_fp, FD_STEP)
        Tx_err = float(np.max(np.abs(Tx - Tx_fd)))
        Ty_err = float(np.max(np.abs(Ty - Ty_fd)))
        for matrix_name, A, B in (("inner_Tx", Tx, Tx_fd), ("inner_Ty", Ty, Ty_fd)):
            for row in range(2):
                for col in range(2):
                    jacobian_rows.append({
                        "test_id": 0, "matrix_name": matrix_name,
                        "row": row, "column": col,
                        "analytic": A[row, col], "finite_difference": B[row, col],
                        "abs_error": abs(A[row, col] - B[row, col]),
                        "scaled_relative_error": abs(A[row, col] - B[row, col]) / max(1.0, abs(A[row, col]), abs(B[row, col])),
                    })

        red = reduced_equilibrium_quantities(x_deriv_test, PARAMS)
        JH_fd = finite_difference_jacobian(
            lambda xx: reduced_equilibrium_quantities(xx, PARAMS)["H"], x_deriv_test, FD_STEP
        )
        JH_err = float(np.max(np.abs(red["JH"] - JH_fd)))
        for row in range(2):
            for col in range(2):
                jacobian_rows.append({
                    "test_id": 0, "matrix_name": "reduced_equilibrium_JH",
                    "row": row, "column": col,
                    "analytic": red["JH"][row, col], "finite_difference": JH_fd[row, col],
                    "abs_error": abs(red["JH"][row, col] - JH_fd[row, col]),
                    "scaled_relative_error": abs(red["JH"][row, col] - JH_fd[row, col]) / max(1.0, abs(red["JH"][row, col]), abs(JH_fd[row, col])),
                })
        add_check(checks, "Inner fixed-point derivatives Tx and Ty agree with central differences",
                  max(Tx_err, Ty_err) < JACOBIAN_ABS_TOL,
                  value={"Tx_max_abs_error": Tx_err, "Ty_max_abs_error": Ty_err}, threshold=JACOBIAN_ABS_TOL)
        add_check(checks, "Reduced equilibrium Jacobian JH agrees with central differences",
                  JH_err < REDUCED_JAC_ABS_TOL,
                  value=JH_err, threshold=REDUCED_JAC_ABS_TOL)
        metrics.update({"inner_Tx_max_abs_error": Tx_err,
                        "inner_Ty_max_abs_error": Ty_err,
                        "reduced_JH_max_abs_error": JH_err})
        progress.done("Task 7/9：内层映射与约化平衡方程解析导数验证完成")

        # Task 8: 求解正地方病平衡点并核验完整六维 ODE 残差与 H(x) 的一致性。
        x_star, root_candidates = solve_positive_endemic_equilibrium(PARAMS, ROOT_TOL_TIGHT)
        Y_star, reduced_star = reconstruct_full_equilibrium(x_star, PARAMS)
        H_star = reduced_star["H"]
        full_residual = model_rhs(0.0, Y_star, PARAMS)
        full_residual_norm = float(np.linalg.norm(full_residual, ord=np.inf))
        H_residual_norm = float(np.linalg.norm(H_star, ord=np.inf))
        identity_error = float(np.max(np.abs(full_residual[:2] + H_star)))
        pstar_error = float(np.max(np.abs(Y_star[2:4] - reduced_star["xbar"])))
        fixed_point_star_error = float(np.linalg.norm(
            mobility_fixed_point_map(reduced_star["y"], x_star, PARAMS) - reduced_star["y"], ord=np.inf
        ))
        equilibrium_ok = (
            np.all(x_star > POSITIVE_ROOT_MIN)
            and np.all(x_star < 1.0)
            and H_residual_norm < EQUILIBRIUM_RESIDUAL_TOL
            and full_residual_norm < EQUILIBRIUM_RESIDUAL_TOL
            and identity_error < IDENTITY_TOL
            and pstar_error < IDENTITY_TOL
            and fixed_point_star_error < FP_RESIDUAL_TOL
        )
        add_check(checks, "Full ODE equilibrium residual agrees with reduced H(x) residual",
                  equilibrium_ok,
                  value={"x_star": x_star, "H_residual_inf": H_residual_norm,
                         "full_ODE_residual_inf": full_residual_norm,
                         "dx_plus_H_identity_error": identity_error,
                         "Pstar_equals_xbar_error": pstar_error,
                         "mobility_fixed_point_residual": fixed_point_star_error},
                  threshold={"equilibrium_residual": EQUILIBRIUM_RESIDUAL_TOL,
                             "algebraic_identity": IDENTITY_TOL})
        metrics.update({
            "endemic_x_star": x_star,
            "endemic_mobility_a_b": reduced_star["y"],
            "endemic_xbar_star": reduced_star["xbar"],
            "endemic_P_star": Y_star[2:4],
            "endemic_F_star": Y_star[4:6],
            "endemic_theta_star": route_risk(Y_star[2:4], PARAMS),
            "endemic_H_residual_inf": H_residual_norm,
            "endemic_full_ODE_residual_inf": full_residual_norm,
            "endemic_dx_plus_H_identity_error": identity_error,
            "endemic_Pstar_xbar_error": pstar_error,
            "endemic_inner_fp_residual": fixed_point_star_error,
            "endemic_root_candidates": root_candidates,
        })
        progress.done("Task 8/9：正地方病平衡点重构与六维残差核验完成")

        # Task 9a: 平衡点根求解容差稳定性。
        x_coarse, _ = solve_positive_endemic_equilibrium(PARAMS, ROOT_TOL_COARSE)
        x_tight, _ = solve_positive_endemic_equilibrium(PARAMS, ROOT_TOL_TIGHT)
        root_precision_difference = float(np.max(np.abs(x_coarse - x_tight)))
        add_check(checks, "Endemic equilibrium is stable under tighter root tolerance",
                  root_precision_difference < SOLVER_STABILITY_TOL,
                  value=root_precision_difference, threshold=SOLVER_STABILITY_TOL)
        metrics["root_precision_max_difference"] = root_precision_difference
        progress.done("Task 9a/9：平衡点求根精度稳定性检查完成")

        # Task 9b: ODE 精度稳定性；同一初值、同一输出时间网格，仅改变 rtol/atol。
        precision_y0 = np.array([0.04, 0.01, 0.0, 0.0, 0.0, 0.0])
        precision_t = np.linspace(0.0, ODE_T_END, ODE_N_OUTPUT)
        coarse_sol = solve_ivp(
            lambda t, y: model_rhs(t, y, PARAMS), (0.0, ODE_T_END), precision_y0,
            method=ODE_METHOD, t_eval=precision_t, rtol=1.0e-7, atol=1.0e-9,
        )
        tight_sol = solve_ivp(
            lambda t, y: model_rhs(t, y, PARAMS), (0.0, ODE_T_END), precision_y0,
            method=ODE_METHOD, t_eval=precision_t, rtol=1.0e-11, atol=1.0e-13,
        )
        if not coarse_sol.success or not tight_sol.success:
            raise RuntimeError("ODE 精度对照求解失败。")
        ode_precision_difference = float(np.max(np.abs(coarse_sol.y - tight_sol.y)))
        add_check(checks, "ODE trajectory is stable under tighter solver tolerances",
                  ode_precision_difference < SOLVER_STABILITY_TOL,
                  value=ode_precision_difference, threshold=SOLVER_STABILITY_TOL)
        metrics["ode_precision_max_difference"] = ode_precision_difference
        progress.done("Task 9b/9：ODE 求解精度稳定性检查完成")

        # 另外检查可行域边界向量场方向（解析边界条件）。
        boundary_signs = []
        Ybase = np.array([0.35, 0.25, 0.40, 0.30, 0.20, 0.15])
        for idx in range(6):
            for boundary_value, expected_sign in ((0.0, "nonnegative"), (1.0, "nonpositive")):
                Yb = Ybase.copy()
                Yb[idx] = boundary_value
                fb = model_rhs(0.0, Yb, PARAMS)
                value = float(fb[idx])
                if expected_sign == "nonnegative":
                    ok = value >= -IDENTITY_TOL
                else:
                    ok = value <= IDENTITY_TOL
                boundary_signs.append(ok)
        # 疲劳上边界 F_i=1 时 r_i=0，Fdot_i=-delta_i<0；上述检查覆盖此性质。
        boundary_ok = all(boundary_signs)
        add_check(checks, "Vector field points inward on all six state-space boundaries", boundary_ok,
                  value=all(boundary_signs), threshold="lower boundary >=0; upper boundary <=0")

        # 收集核心诊断图所需轨迹：选取非 DFE 的第 2 条轨迹（case_id=1）。
        representative_trajectory = next(item for item in trajectory_results if item["case_id"] == 1)
        if first_fp_history is None:
            first_fp_history = np.array([1.0e-2, 1.0e-4, 1.0e-6])

        # 汇总核心数值与检查状态。
        metrics.update({
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["passed"]),
            "all_checks_passed": all(c["passed"] for c in checks),
            "boundary_vector_field_all_ok": boundary_ok,
            "random_seed": RANDOM_SEED,
            "ode_time_end": ODE_T_END,
            "ode_output_points": ODE_N_OUTPUT,
        })

        # 创建所有输出路径；同一运行使用唯一时间戳，绝不覆盖旧结果。
        figure_dir = result_dir / f"run_{stamp}"
        figure_dir.mkdir(exist_ok=False)
        figure_base = figure_dir / "basic_model_validation_fixed"
        report_path = unique_path(result_dir / f"model_validation_{stamp}.txt")
        param_path = unique_path(result_dir / f"{SCRIPT_NAME}_参数_{stamp}.txt")
        log_path = unique_path(result_dir / f"{SCRIPT_NAME}_日志_{stamp}.txt")
        feasibility_path = unique_path(result_dir / f"feasibility_validation_{stamp}.csv")
        fixed_point_path = unique_path(result_dir / f"fixed_point_validation_{stamp}.csv")
        jacobian_path = unique_path(result_dir / f"jacobian_validation_{stamp}.csv")
        json_path = unique_path(result_dir / f"baseline_validation_{stamp}.json")

        # CSV 与 JSON 在内存中完成组织后集中写盘。
        if SAVE_CSV:
            write_csv_once(feasibility_path, feasibility_rows)
            write_csv_once(fixed_point_path, fixed_point_rows)
            write_csv_once(jacobian_path, jacobian_rows)
        if SAVE_JSON:
            json_payload = {
                "script_name": SCRIPT_NAME,
                "timestamp": stamp,
                "model_state_order": ["x1", "x2", "P1", "P2", "F1", "F2"],
                "parameters": PARAMS,
                "metrics": metrics,
                "checks": checks,
                "notes": [
                    "Transient dynamics are integrated using the full six-dimensional ODE.",
                    "The inner mobility fixed point is used only in the reduced endemic-equilibrium calculation.",
                    "Risk perception is driven by geographical effective prevalence xbar.",
                    "Dense matrices are used because the current model dimensions are only 2 and 6.",
                ],
                "software": {
                    "python": sys.version,
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "matplotlib": matplotlib.__version__,
                    "platform": platform.platform(),
                },
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(to_builtin(json_payload), f, ensure_ascii=False, indent=2, allow_nan=False)

        # 诊断图 PNG/EPS/PDF；单张图固定 (7.2,4.8) 英寸，600 DPI。
        figure_paths = create_diagnostic_figure(
            figure_base, representative_trajectory, first_fp_history,
            representative_Ja, representative_Jfd,
        )

        end_dt = datetime.now()
        elapsed = time.perf_counter() - progress.start_clock
        end_dt_text = end_dt.strftime("%Y-%m-%d %H:%M:%S")
        report_text = build_model_report(checks, metrics, start_dt_text, end_dt_text, elapsed)
        if SAVE_TEXT_REPORT:
            report_path.write_text(report_text, encoding="utf-8")
        if SAVE_PARAMETER_RECORD:
            param_path.write_text(parameter_record_text(result_dir, stamp), encoding="utf-8")

        # 运行日志先保存在内存中，末尾一次性写入。
        progress.finish("基础模型验证模块运行结束")
        if SAVE_RUN_LOG:
            log_lines = list(progress.lines)
            log_lines += [
                "",
                "[Important numerical values]",
                f"R0 = {dfe['R0']:.12g}",
                f"a_lower = {contraction['a_lower']:.12g}",
                f"b_lower = {contraction['b_lower']:.12g}",
                f"C1 = {contraction['C1']:.12g}",
                f"C2 = {contraction['C2']:.12g}",
                f"L = {contraction['L']:.12g}",
                f"endemic x* = {x_star.tolist()}",
                f"endemic (a,b) = {reduced_star['y'].tolist()}",
                f"endemic xbar* = {reduced_star['xbar'].tolist()}",
                f"endemic P* = {Y_star[2:4].tolist()}",
                f"endemic F* = {Y_star[4:6].tolist()}",
                f"H residual inf = {H_residual_norm:.12g}",
                f"full ODE residual inf = {full_residual_norm:.12g}",
                f"full Jacobian max abs error = {max_full_jac_abs:.12g}",
                f"reduced JH max abs error = {JH_err:.12g}",
                f"ODE precision max difference = {ode_precision_difference:.12g}",
                f"all checks passed = {all(c['passed'] for c in checks)}",
                "",
                "[Output files]",
                str(report_path), str(param_path), str(log_path),
                str(feasibility_path), str(fixed_point_path), str(jacobian_path), str(json_path),
                *figure_paths,
            ]
            log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        print("\n" + "=" * 88, flush=True)
        print("基础模型验证结果汇总 / BASIC MODEL VALIDATION SUMMARY", flush=True)
        print(f"通过测试：{sum(1 for c in checks if c['passed'])}/{len(checks)}", flush=True)
        print(f"R0 = {dfe['R0']:.3f}", flush=True)
        print(f"L = {contraction['L']:.3f}", flush=True)
        print(f"地方病平衡点 x* = ({x_star[0]:.3f}, {x_star[1]:.3f})", flush=True)
        print(f"六维 ODE 平衡残差 = {full_residual_norm:.3e}", flush=True)
        print(f"完整 Jacobian 最大误差 = {max_full_jac_abs:.3e}", flush=True)
        print(f"约化 Jacobian 最大误差 = {JH_err:.3e}", flush=True)
        print(f"结果目录：{result_dir}", flush=True)
        for path in [report_path, param_path, log_path, feasibility_path, fixed_point_path, jacobian_path, json_path] + [Path(x) for x in figure_paths]:
            if Path(path).exists():
                print(f"已生成：{path}", flush=True)

        if not all(c["passed"] for c in checks):
            print("\n警告：存在未通过的基础检查。请先查看 model_validation 与运行日志，不要直接进入实验1。", flush=True)

    except Exception as exc:
        progress.emit(f"程序异常终止：{type(exc).__name__}: {exc}")
        progress.lines.append(traceback.format_exc())
        emergency_log = unique_path(result_dir / f"{SCRIPT_NAME}_异常日志_{stamp}.txt")
        emergency_log.write_text("\n".join(progress.lines) + "\n" + traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        # 及时释放轨迹数组、CSV 行缓存和绘图临时对象，避免多次运行时内存累积。
        plt.close("all")
        # 清空大列表，解除对轨迹数组和 CSV 缓冲记录的引用。
        for collection_name in ("feasibility_rows", "fixed_point_rows", "jacobian_rows", "trajectory_results"):
            collection = locals().get(collection_name)
            if isinstance(collection, list):
                collection.clear()
        plt.close("all")
        gc.collect()


if __name__ == "__main__":
    mp.freeze_support()  # Windows 打包/多进程兼容
    main()
