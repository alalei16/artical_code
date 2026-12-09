# -*- coding: utf-8 -*-
"""
实验2：地方病平衡点存在性、比较矩阵与区域 P-matrix 严格验证

本程序依据论文 Section 3.4 的比较矩阵构造、比较平衡点定位引理、
区域 P-matrix 唯一性定理（Theorem 3.5），以及 Appendix C.1-C.4
的解析导数公式编写。

主要工作：
1. 沿用已验证的基准参数，并保留七个有代表性的传播率情景；
2. 按模型公式计算 DFE 基本再生数 R0、原比较矩阵 A_lb 和内层收缩常数 L；
3. 对 M(a,b)=L(a,b)Z(a,b) 的四个元素进行区间分支定界，得到 A_cmp 的
   可验证下界和上界；
4. 使用严格下界矩阵 A_cmp_lower 构造保守比较 SIS 系统；
5. 通过 Perron 向量下解和区间向下舍入的单调迭代，构造比较平衡点的
   严格正下界 x_minus_lower；
6. 在 Omega_safe=[x_minus_lower_1,1]×[x_minus_lower_2,1] 上，使用
   mpmath.iv 区间运算和分支定界，验证 J11>0、J22>0、det(J_H)>0；
7. 使用 Appendix C.1-C.4 的解析 Jacobian，并以中心有限差分独立核验；
8. 对约化地方病平衡方程进行多初值求根，重构完整六维平衡状态并检查残差；
9. 输出中文日志、中文参数记录、中文 CSV 和中文图形；所有文件名均为英文。

严格性说明：
- A_cmp_lower 是通过向外舍入区间计算得到的 A_cmp 逐元素下界，且进一步
  与 A_lb 的严格区间下界取最大值，因此仍是 A_cmp 的合法逐元素下界。
- 若 rho(D_gamma^{-1} A_cmp_lower)>1，则比较系统存在唯一正平衡点；
  该比较系统的平衡点不大于修订理论中的精确比较平衡点。
- x_minus_lower 是从严格下解出发、每一步取区间像的向下舍入端点得到的，
  因而不高于保守比较系统的精确正平衡点。Omega_safe 因此包含所有原模型
  的正地方病平衡点。
- 只有当区间分支定界把 Omega_safe 的每一个子盒都认证为三个主子式严格
  为正时，程序才输出“区域 P-matrix 已严格认证”。
- 网格和随机抽样仅为诊断，不作为连续区域证明。
- 多初值只找到一个根仅是数值证据；唯一性结论必须同时依赖区域区间认证。

运行方法：
    python experiment2_endemic_equilibrium_existence_uniqueness.py

依赖安装：
    pip install numpy scipy matplotlib mpmath

建议使用 Python 3.10 或更高版本。
"""

# =============================================================================
# 0. 导入程序包与全局参数
# =============================================================================

import os
import csv
import json
import math
import time
import heapq
import platform
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares, root

import mpmath as mp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ------------------------- 原实验2基准参数：保持不变 -------------------------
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

# 保留原实验2的七个共同传播率倍数。
SCENARIOS = [
    {"名称": "亚临界情景_R0小于1", "倍数": 0.380},
    {"名称": "阈值下方情景", "倍数": 0.387},
    {"名称": "阈值上方情景", "倍数": 0.390},
    {"名称": "改进比较条件首次通过情景", "倍数": 0.440},
    {"名称": "原存在条件附近情景", "倍数": 0.500},
    {"名称": "基准参数情景", "倍数": 1.000},
    {"名称": "高传播率情景", "倍数": 1.200},
]

# ------------------------- 内层固定点和外层求根设置 -------------------------
INNER_FP_TOL = 1.0e-13
INNER_FP_MAX_ITER = 20000
OUTER_ROOT_TOL = 1.0e-9
ROOT_DEDUP_TOL = 1.0e-6
POSITIVE_ROOT_THRESHOLD = 1.0e-6
ROOT_MAX_NFEV = 1200
ROOT_SEED_LEVELS = np.linspace(0.01, 0.99, 9)
EXTRA_ROOT_SEEDS = [
    [0.005, 0.30], [0.30, 0.005], [0.005, 0.80], [0.80, 0.005],
    [0.15, 0.70], [0.70, 0.15], [0.35, 0.85], [0.85, 0.35],
]

# ------------------------- 普通数值诊断设置 -------------------------
FD_STEP = 1.0e-5
FD_ACCEPT_TOL = 2.0e-6
FD_RANDOM_POINTS = 5
FULL_DOMAIN_GRID_SIZE = 17
FULL_DOMAIN_RANDOM_POINTS = 100
DOMAIN_EPS = 1.0e-4
RANDOM_SEED = 20261120

# ------------------------- 区间运算和分支定界设置 -------------------------
INTERVAL_DPS = 40
A_CMP_MIN_TOL = 1.0e-9
A_CMP_MAX_BOXES = 100000
REGION_CERT_MAX_BOXES = 100000
REGION_CERT_MAX_DEPTH = 40
REGION_CERT_POSITIVE_MARGIN = 1.0e-12
COMPARISON_ITER_TOL = 1.0e-13
COMPARISON_ITER_MAX = 200000

# mpmath.iv 使用向外舍入区间运算。
mp.iv.dps = INTERVAL_DPS
_IV_TYPE = type(mp.iv.mpf(0))

# ------------------------- 输出和绘图设置 -------------------------
FIG_DPI = 600
FIG_WIDTH = 7.2
FIG_HEIGHT = 4.8
SAVE_PNG = True
SAVE_EPS = True
SAVE_PDF = True

LOG_HANDLE = None


# =============================================================================
# 1. 通用工具函数
# =============================================================================

def make_timestamp():
    """生成唯一时间戳，避免不同运行的结果相互覆盖。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def log(message):
    """将中文信息同步写入控制台和日志文件。"""
    text = str(message)
    print(text, flush=True)
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(text + "\n")
        LOG_HANDLE.flush()


def I(value, upper=None):
    """将数值转换为 mpmath 向外舍入区间，并同时包住十进制与二进制表示。"""
    if upper is None and isinstance(value, _IV_TYPE):
        return value

    def single_hull(item):
        # 参数常以十进制文本给出，但 Python 实际运算使用二进制浮点。
        # 同时包住两种表示，避免区间证明遗漏任一解释下的真实输入值。
        if isinstance(item, (float, np.floating)):
            decimal_interval = mp.iv.mpf(str(float(item)))
            binary_interval = mp.iv.mpf(float(item))
            lower = min(float(decimal_interval.a), float(binary_interval.a))
            upper_value = max(float(decimal_interval.b), float(binary_interval.b))
            lower = math.nextafter(lower, -math.inf)
            upper_value = math.nextafter(upper_value, math.inf)
            return mp.iv.mpf([lower, upper_value])
        return mp.iv.mpf(item)

    if upper is None:
        return single_hull(value)

    lower_interval = single_hull(value)
    upper_interval = single_hull(upper)
    lower = min(float(lower_interval.a), float(upper_interval.a))
    upper_value = max(float(lower_interval.b), float(upper_interval.b))
    lower = math.nextafter(lower, -math.inf)
    upper_value = math.nextafter(upper_value, math.inf)
    return mp.iv.mpf([lower, upper_value])


def iv_lower_float(value):
    """取区间下端点并再向负无穷方向移动一个浮点单位。"""
    return math.nextafter(float(value.a), -math.inf)


def iv_upper_float(value):
    """取区间上端点并再向正无穷方向移动一个浮点单位。"""
    return math.nextafter(float(value.b), math.inf)


def iv_contains_zero(value):
    """判断区间是否包含零。"""
    return bool(value.a <= 0) and bool(value.b >= 0)


def interval_matmul(a, b):
    """执行 2×2 或兼容小矩阵的区间矩阵乘法。"""
    rows = len(a)
    inner = len(b)
    cols = len(b[0])
    result = []
    for i in range(rows):
        row = []
        for j in range(cols):
            value = I(0)
            for k in range(inner):
                value = value + a[i][k] * b[k][j]
            row.append(value)
        result.append(row)
    return result


def interval_matadd(a, b):
    """区间矩阵相加。"""
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))]
            for i in range(len(a))]


def interval_inverse_2x2(a):
    """计算 2×2 区间矩阵的逆；若行列式区间包含零则返回失败。"""
    determinant = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    if iv_contains_zero(determinant):
        return None, determinant
    inverse = [
        [a[1][1] / determinant, -a[0][1] / determinant],
        [-a[1][0] / determinant, a[0][0] / determinant],
    ]
    return inverse, determinant


def write_csv_chinese(path, rows):
    """以 UTF-8-SIG 编码写入中文表头和中文内容。"""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    """递归转换 NumPy 数据类型，并将 NaN/Inf 转换为 null。"""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def validate_parameters(p):
    """检查模型参数的基本数学约束。"""
    required = list(BASE_PARAMS.keys())
    missing = [key for key in required if key not in p]
    if missing:
        raise ValueError(f"模型参数缺失：{missing}")

    positive = [
        "N1", "N2", "beta1", "beta2", "gamma1", "gamma2",
        "sigma1", "sigma2", "KP", "delta1", "delta2",
    ]
    for key in positive:
        if p[key] <= 0:
            raise ValueError(f"参数 {key} 必须严格为正。")

    if not (0.0 < p["q1"] < 1.0 and 0.0 < p["q2"] < 1.0):
        raise ValueError("q1、q2 必须属于 (0,1)。")
    if not (0.0 <= p["eta1"] <= 1.0 and 0.0 <= p["eta2"] <= 1.0):
        raise ValueError("eta1、eta2 必须属于 [0,1]。")
    if not (0.0 <= p["omega"] <= 1.0):
        raise ValueError("omega 必须属于 [0,1]。")
    if p["alpha1"] < 0.0 or p["alpha2"] < 0.0:
        raise ValueError("alpha1、alpha2 必须非负。")



def configure_plot_font():
    """优先使用 Times New Roman；若不可用则回退到 DejaVu Serif。"""
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        active = "Times New Roman"
    except Exception:
        active = "DejaVu Serif"

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [active],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "savefig.dpi": FIG_DPI,
    })
    return active


def save_figure(fig, output_dir, figure_name):
    """统一导出 PNG、EPS、PDF；PNG/PDF 透明，EPS 保持白底兼容性。"""
    paths = []
    if SAVE_PNG:
        path = output_dir / f"experiment2_endemic_equilibrium_existence_uniqueness_{figure_name}.png"
        fig.savefig(path, dpi=FIG_DPI, format="png", transparent=True)
        paths.append(path)
    if SAVE_EPS:
        path = output_dir / f"experiment2_endemic_equilibrium_existence_uniqueness_{figure_name}.eps"
        fig.savefig(path, dpi=FIG_DPI, format="eps", transparent=False)
        paths.append(path)
    if SAVE_PDF:
        path = output_dir / f"experiment2_endemic_equilibrium_existence_uniqueness_{figure_name}.pdf"
        fig.savefig(path, dpi=FIG_DPI, format="pdf", transparent=True)
        paths.append(path)
    plt.close(fig)
    return paths


# =============================================================================
# 2. 模型函数：风险感知、疲劳响应和内层移动固定点
# =============================================================================

def phi(z, kp):
    """风险感知函数 phi(z)=z/(KP+z)。"""
    return z / (kp + z)


def phi_prime(z, kp):
    """风险感知函数的一阶导数。"""
    return kp / (kp + z) ** 2


def mobility_response(theta, q, eta, delta, alpha):
    """平衡移动比例 m_i(theta)。"""
    denominator = delta + alpha * eta * theta
    return q * (1.0 - eta * delta * theta / denominator)


def mobility_response_prime(theta, q, eta, delta, alpha):
    """Appendix C.2 中 m_i'(theta) 的解析表达式。"""
    denominator = delta + alpha * eta * theta
    return -q * eta * delta ** 2 / denominator ** 2


def mobility_response_interval(theta, q, eta, delta, alpha):
    """使用区间运算计算 m_i(theta)。"""
    qv, etav = I(q), I(eta)
    deltav, alphav = I(delta), I(alpha)
    return qv * (1 - etav * deltav * theta /
                 (deltav + alphav * etav * theta))


def mobility_prime_interval(theta, q, eta, delta, alpha):
    """使用区间运算计算 m_i'(theta)。"""
    qv, etav = I(q), I(eta)
    deltav, alphav = I(delta), I(alpha)
    return -qv * etav * deltav ** 2 / (
        deltav + alphav * etav * theta
    ) ** 2


def mobility_lower_bounds(p):
    """根据 theta_max=1/(KP+1) 计算移动比例全局下界。"""
    theta_max = 1.0 / (p["KP"] + 1.0)
    a_lower = mobility_response(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_lower = mobility_response(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    return float(a_lower), float(b_lower), float(theta_max)


def contraction_constant(p):
    """计算 Appendix C.2 和正文式 (63)-(65) 中的内层收缩上界。"""
    a_lower, b_lower, _ = mobility_lower_bounds(p)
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
    return {
        "a_lower": float(a_lower),
        "b_lower": float(b_lower),
        "C1": float(c1),
        "C2": float(c2),
        "L1": float(l1),
        "L2": float(l2),
        "L": float(max(l1, l2)),
    }


def effective_prevalence(a, b, x, p):
    """计算地理有效感染率 z_1、z_2 及两个分母。"""
    x1, x2 = float(x[0]), float(x[1])
    n1, n2 = p["N1"], p["N2"]
    d1 = (1.0 - a) * n1 + b * n2
    d2 = a * n1 + (1.0 - b) * n2
    z1 = ((1.0 - a) * n1 * x1 + b * n2 * x2) / d1
    z2 = (a * n1 * x1 + (1.0 - b) * n2 * x2) / d2
    return np.array([z1, z2], dtype=float), float(d1), float(d2)


def route_risk(z, p):
    """计算两条跨区域通勤路线的风险指标。"""
    z1, z2 = float(z[0]), float(z[1])
    w = p["omega"]
    theta12 = w * phi(z1, p["KP"]) + (1.0 - w) * phi(z2, p["KP"])
    theta21 = w * phi(z2, p["KP"]) + (1.0 - w) * phi(z1, p["KP"])
    return np.array([theta12, theta21], dtype=float)


def mobility_map(y, x, p):
    """内层移动固定点映射 T(y;x)，其中 y=(a,b)。"""
    a, b = float(y[0]), float(y[1])
    z, _, _ = effective_prevalence(a, b, x, p)
    theta12, theta21 = route_risk(z, p)
    t1 = mobility_response(
        theta12, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    t2 = mobility_response(
        theta21, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    return np.array([t1, t2], dtype=float)


def solve_inner_fixed_point(x, p, tol=INNER_FP_TOL,
                            max_iter=INNER_FP_MAX_ITER):
    """用 Picard 迭代求唯一内层移动固定点。"""
    a_lower, b_lower, _ = mobility_lower_bounds(p)
    y = np.array([
        0.5 * (a_lower + p["q1"]),
        0.5 * (b_lower + p["q2"]),
    ], dtype=float)

    for iteration in range(1, max_iter + 1):
        y_new = mobility_map(y, x, p)
        step = float(np.linalg.norm(y_new - y, ord=np.inf))
        y = y_new
        if step <= tol:
            residual = float(np.linalg.norm(mobility_map(y, x, p) - y,
                                            ord=np.inf))
            return y, iteration, residual, True

    residual = float(np.linalg.norm(mobility_map(y, x, p) - y,
                                     ord=np.inf))
    return y, max_iter, residual, False


# =============================================================================
# 3. DFE 指标、原存在条件和比较矩阵 A_cmp
# =============================================================================

def spectral_radius_float(matrix):
    """计算普通双精度矩阵的谱半径，用于显示和交叉检查。"""
    eigenvalues = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return float(np.max(np.abs(eigenvalues)))


def spectral_radius_2x2_interval(matrix, p):
    """对正 2×2 矩阵计算谱半径的区间包络。"""
    g1, g2 = I(p["gamma1"]), I(p["gamma2"])
    b00 = I(matrix[0][0]) / g1
    b01 = I(matrix[0][1]) / g1
    b10 = I(matrix[1][0]) / g2
    b11 = I(matrix[1][1]) / g2
    discriminant = (b00 - b11) ** 2 + 4 * b01 * b10
    rho = (b00 + b11 + mp.iv.sqrt(discriminant)) / 2
    return iv_lower_float(rho), iv_upper_float(rho)


def compute_A_lb_interval(p):
    """用区间运算计算原论文 A_lb 的逐元素严格下界。"""
    n1, n2 = I(p["N1"]), I(p["N2"])
    q1, q2 = I(p["q1"]), I(p["q2"])
    beta1, beta2 = I(p["beta1"]), I(p["beta2"])
    kp = I(p["KP"])
    theta_max = I(1) / (kp + 1)

    a_lower = mobility_response_interval(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_lower = mobility_response_interval(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )

    z_lower = [
        [
            (1 - q1) * n1 / (n1 + q2 * n2),
            b_lower * n2 / (n1 + q2 * n2),
        ],
        [
            a_lower * n1 / (q1 * n1 + n2),
            (1 - q2) * n2 / (q1 * n1 + n2),
        ],
    ]
    l_lower = [
        [(1 - q1) * beta1, a_lower * beta2],
        [b_lower * beta1, (1 - q2) * beta2],
    ]
    a_lb_iv = interval_matmul(l_lower, z_lower)
    a_lb_lower = np.array([
        [iv_lower_float(a_lb_iv[i][j]) for j in range(2)]
        for i in range(2)
    ], dtype=float)
    return a_lb_lower, a_lb_iv, iv_lower_float(a_lower), iv_lower_float(b_lower)


def compute_dfe_matrix(p):
    """按 DFE 居留矩阵构造 A0 和 R0。"""
    n1, n2 = p["N1"], p["N2"]
    q1, q2 = p["q1"], p["q2"]
    pi0 = np.array([[1.0 - q1, q1], [q2, 1.0 - q2]], dtype=float)
    n_geo0 = pi0.T @ np.array([n1, n2], dtype=float)
    z_matrix = np.diag(1.0 / n_geo0) @ pi0.T @ np.diag([n1, n2])
    l_matrix = pi0 @ np.diag([p["beta1"], p["beta2"]])
    a0 = l_matrix @ z_matrix
    dgamma = np.diag([p["gamma1"], p["gamma2"]])
    r0 = spectral_radius_float(np.diag([1.0 / p["gamma1"],
                                        1.0 / p["gamma2"]]) @ a0)
    return a0, dgamma, r0


def interval_M_matrix(a_lo, a_hi, b_lo, b_hi, p):
    """在一个移动比例子盒上，用区间运算包络 M(a,b)=L(a,b)Z(a,b)。"""
    a, b = I(a_lo, a_hi), I(b_lo, b_hi)
    n1, n2 = I(p["N1"]), I(p["N2"])
    beta1, beta2 = I(p["beta1"]), I(p["beta2"])
    d1 = (1 - a) * n1 + b * n2
    d2 = a * n1 + (1 - b) * n2

    z_matrix = [
        [(1 - a) * n1 / d1, b * n2 / d1],
        [a * n1 / d2, (1 - b) * n2 / d2],
    ]
    l_matrix = [
        [(1 - a) * beta1, a * beta2],
        [b * beta1, (1 - b) * beta2],
    ]
    return interval_matmul(l_matrix, z_matrix)


def mobility_search_box(p):
    """构造包含真实移动比例区域 Q 的略微外扩区间盒。"""
    kp = I(p["KP"])
    theta_max = I(1) / (kp + 1)
    a_min_iv = mobility_response_interval(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_min_iv = mobility_response_interval(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    # 下界向下、上界向上舍入，确保搜索盒包含真实 Q。
    a_lo = iv_lower_float(a_min_iv)
    b_lo = iv_lower_float(b_min_iv)
    a_hi = iv_upper_float(I(p["q1"]))
    b_hi = iv_upper_float(I(p["q2"]))
    outer = (a_lo, a_hi, b_lo, b_hi)
    inner = (iv_upper_float(a_min_iv), iv_lower_float(I(p["q1"])),
             iv_upper_float(b_min_iv), iv_lower_float(I(p["q2"])))
    return outer, inner


def minimize_M_entry_interval(p, row, col, tolerance=A_CMP_MIN_TOL,
                              max_boxes=A_CMP_MAX_BOXES):
    """区间分支定界求 M_ij 在 Q 上的全局最小值包络。"""
    outer, inner = mobility_search_box(p)
    a_lo, a_hi, b_lo, b_hi = outer
    ia_lo, ia_hi, ib_lo, ib_hi = inner
    # 当可行边长为零时，用整个外盒上的上端点作保守上界。
    has_inner_box = ia_lo <= ia_hi and ib_lo <= ib_hi

    def feasible_upper(aa, bb):
        a = min(max(aa, ia_lo), ia_hi)
        b = min(max(bb, ib_lo), ib_hi)
        return iv_upper_float(interval_M_matrix(a, a, b, b, p)[row][col])

    def evaluate_box(box):
        aa, ab, ba, bb = box
        matrix = interval_M_matrix(aa, ab, ba, bb, p)
        entry = matrix[row][col]
        return iv_lower_float(entry), iv_upper_float(entry)

    # 将采样点投影到内盒，再计算全局最小值的上界。
    test_points = [
        (a_lo, b_lo), (a_lo, b_hi), (a_hi, b_lo), (a_hi, b_hi),
        ((a_lo + a_hi) / 2.0, (b_lo + b_hi) / 2.0),
    ]
    initial_box = outer
    lower, upper = evaluate_box(initial_box)
    best_upper = min(feasible_upper(a, b) for a, b in test_points) if has_inner_box else upper
    serial = 0
    heap = [(lower, serial, initial_box, upper)]
    evaluated_boxes = 1

    while heap and evaluated_boxes + 2 <= max_boxes:
        global_lower = heap[0][0]
        if best_upper - global_lower <= tolerance:
            break

        lower, _, box, upper = heapq.heappop(heap)
        aa, ab, ba, bb = box
        width_a = ab - aa
        width_b = bb - ba

        if width_a >= width_b:
            middle = 0.5 * (aa + ab)
            if middle <= aa or middle >= ab:
                heapq.heappush(heap, (lower, serial, box, upper))
                break
            children = [
                (aa, middle, ba, bb),
                (middle, ab, ba, bb),
            ]
        else:
            middle = 0.5 * (ba + bb)
            if middle <= ba or middle >= bb:
                heapq.heappush(heap, (lower, serial, box, upper))
                break
            children = [
                (aa, ab, ba, middle),
                (aa, ab, middle, bb),
            ]

        for child in children:
            child_lower, child_upper = evaluate_box(child)
            ca = 0.5 * (child[0] + child[1])
            cb = 0.5 * (child[2] + child[3])
            if has_inner_box:
                best_upper = min(best_upper, feasible_upper(ca, cb))
            serial += 1
            heapq.heappush(heap, (child_lower, serial, child, child_upper))
            evaluated_boxes += 1

    # 当前堆中的盒子仍完整覆盖原始 Q，因此最小下界是全局有效下界。
    global_lower = min(item[0] for item in heap) if heap else best_upper
    gap = max(0.0, best_upper - global_lower)
    converged = bool(gap <= tolerance)

    return {
        "下界": float(global_lower),
        "上界": float(best_upper),
        "区间宽度": float(gap),
        "分支盒数": int(evaluated_boxes),
        "达到设定精度": converged,
        "搜索盒": [a_lo, a_hi, b_lo, b_hi],
    }


def compute_comparison_matrix(p):
    """计算 A_cmp 的区间包络及用于定理验证的保守下界矩阵。"""
    a_lb_lower, a_lb_iv, a_lower, b_lower = compute_A_lb_interval(p)
    entry_results = [[None, None], [None, None]]
    a_cmp_raw_lower = np.zeros((2, 2), dtype=float)
    a_cmp_upper = np.zeros((2, 2), dtype=float)

    for i in range(2):
        for j in range(2):
            result = minimize_M_entry_interval(p, i, j)
            entry_results[i][j] = result
            a_cmp_raw_lower[i, j] = result["下界"]
            a_cmp_upper[i, j] = result["上界"]

    # 两个矩阵均为 A_cmp 的合法下界，取逐元素最大值仍是合法下界。
    a_cmp_lower = np.maximum(a_cmp_raw_lower, a_lb_lower)

    if np.any(a_cmp_upper + 1.0e-12 < a_cmp_lower):
        raise RuntimeError("比较矩阵上下界出现矛盾，请检查区间分支定界实现。")

    mu_cmp_lower, _ = spectral_radius_2x2_interval(a_cmp_lower.tolist(), p)
    _, mu_cmp_upper = spectral_radius_2x2_interval(a_cmp_upper.tolist(), p)
    mu_lb_lower, _ = spectral_radius_2x2_interval(a_lb_lower.tolist(), p)

    # A_cmp_num 是认证上下界的中点近似；A_cmp_cert 是严格逐元素下界。
    # 每个元素的数值近似误差不超过对应区间宽度的一半。
    a_cmp_num = 0.5 * (a_cmp_lower + a_cmp_upper)
    mu_cmp_num = spectral_radius_float(
        np.diag([1.0 / p["gamma1"], 1.0 / p["gamma2"]]) @ a_cmp_num
    )

    return {
        "A_lb_lower": a_lb_lower,
        "A_cmp_raw_lower": a_cmp_raw_lower,
        "A_cmp_lower": a_cmp_lower,
        "A_cmp_cert": a_cmp_lower,
        "A_cmp_num": a_cmp_num,
        "A_cmp_upper": a_cmp_upper,
        "entry_results": entry_results,
        "mu_lb_lower": float(mu_lb_lower),
        "mu_cmp_lower": float(mu_cmp_lower),
        "mu_cmp_cert": float(mu_cmp_lower),
        "mu_cmp_num": float(mu_cmp_num),
        "mu_cmp_upper": float(mu_cmp_upper),
        "A_cmp_ge_A_lb": bool(np.all(a_cmp_lower >= a_lb_lower - 1.0e-14)),
        "A_cmp_minimization_converged": bool(
            all(entry_results[i][j]["达到设定精度"]
                for i in range(2) for j in range(2))
        ),
        "max_A_cmp_interval_width": float(max(
            entry_results[i][j]["区间宽度"]
            for i in range(2) for j in range(2)
        )),
        "a_lower": float(a_lower),
        "b_lower": float(b_lower),
    }


def contraction_upper_bound(p, comparison):
    """对论文中的收缩常数取向上舍入的保守上界。"""
    n1, n2 = I(p["N1"]), I(p["N2"])
    q1, q2, kp, w = I(p["q1"]), I(p["q2"]), I(p["KP"]), I(p["omega"])
    a_low, b_low = I(comparison["a_lower"]), I(comparison["b_lower"])
    c1 = n2 * (q2 + 1 - a_low) / (n1 * (1 - q1) ** 2)
    c2 = n1 * (1 - b_low + q1) / (n2 * (1 - q2) ** 2)
    return max(iv_upper_float(q1 * I(p["eta1"]) / kp * (w * c1 + (1 - w) * c2)),
               iv_upper_float(q2 * I(p["eta2"]) / kp * ((1 - w) * c1 + w * c2)))


def compute_threshold_metrics(p, comparison=None):
    """计算 R0、原存在指标和改进比较矩阵存在指标。"""
    validate_parameters(p)
    bounds = contraction_constant(p)
    a0, dgamma, r0 = compute_dfe_matrix(p)
    a_lb_lower, _, _, _ = compute_A_lb_interval(p)
    mu_lb_lower, _ = spectral_radius_2x2_interval(a_lb_lower.tolist(), p)

    if comparison is None:
        comparison = compute_comparison_matrix(p)

    l_upper = contraction_upper_bound(p, comparison)
    inner_unique = l_upper < 1.0
    original_existence = bool(inner_unique and mu_lb_lower > 1.0)
    improved_existence = bool(
        inner_unique and comparison["mu_cmp_lower"] > 1.0
    )

    return {
        **bounds,
        "A0": a0,
        "Dgamma": dgamma,
        "R0": float(r0),
        "A_lb_lower": a_lb_lower,
        "mu_lb_lower": float(mu_lb_lower),
        "mu_cmp_lower": comparison["mu_cmp_lower"],
        "mu_cmp_upper": comparison["mu_cmp_upper"],
        "L_cert_upper": l_upper,
        "inner_unique_condition": bool(inner_unique),
        "original_existence_condition": original_existence,
        "improved_comparison_existence_condition": improved_existence,
        "A_lb_le_A0": bool(np.all(a_lb_lower <= a0 + 1.0e-12)),
    }


# =============================================================================
# 4. 比较 SIS 系统：严格正下解与比较平衡点下界
# =============================================================================

def comparison_map_interval(x, a_cmp_lower, p):
    """区间计算比较 SIS 映射 T_i(x)=(A_cmp x)_i/(gamma_i+(A_cmp x)_i)。"""
    x1, x2 = I(x[0]), I(x[1])
    a = [[I(a_cmp_lower[i, j]) for j in range(2)] for i in range(2)]
    gamma = [I(p["gamma1"]), I(p["gamma2"])]
    output = []
    for i in range(2):
        pressure = a[i][0] * x1 + a[i][1] * x2
        output.append(pressure / (gamma[i] + pressure))
    return output


def comparison_map_float(x, a_cmp_lower, p):
    """双精度比较 SIS 映射，用于报告平衡点近似值。"""
    pressure = a_cmp_lower @ np.asarray(x, dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    return pressure / (gamma + pressure)


def comparison_equilibrium_lower_bound(a_cmp_lower, mu_lower, p):
    """从严格正下解出发，构造比较平衡点的严格向下舍入下界。"""
    if mu_lower <= 1.0:
        return None

    dgamma_inv = np.diag([1.0 / p["gamma1"], 1.0 / p["gamma2"]])
    b_matrix = dgamma_inv @ a_cmp_lower
    eigenvalues, eigenvectors = np.linalg.eig(b_matrix)
    index = int(np.argmax(eigenvalues.real))
    vector = np.abs(eigenvectors[:, index].real)
    if np.max(vector) <= 0.0 or np.min(vector) <= 0.0:
        raise RuntimeError("无法构造严格正的 Perron 向量。")
    vector = vector / np.max(vector)

    # 使用已认证的谱半径下界选择初始 epsilon，再通过区间运算检查下解条件。
    epsilon = min(0.1, 0.5 * (1.0 - 1.0 / mu_lower))
    subsolution = None
    for _ in range(100):
        candidate = [float(epsilon * vector[0]), float(epsilon * vector[1])]
        image = comparison_map_interval(candidate, a_cmp_lower, p)
        valid = all(bool(image[i].a >= I(candidate[i])) for i in range(2))
        if valid:
            subsolution = candidate
            break
        epsilon *= 0.5

    if subsolution is None:
        raise RuntimeError("区间运算未能确认 Perron 下解条件。")

    # 每一步取 T(x) 的区间下端点，避免普通浮点迭代越过真实比较平衡点。
    x_lower = list(subsolution)
    iterations = 0
    for iterations in range(1, COMPARISON_ITER_MAX + 1):
        image = comparison_map_interval(x_lower, a_cmp_lower, p)
        next_lower = [iv_lower_float(image[i]) for i in range(2)]

        # 当接近机器精度时，保留上一步已认证的下解。
        if any(next_lower[i] < x_lower[i] for i in range(2)):
            break

        difference = max(
            abs(next_lower[0] - x_lower[0]),
            abs(next_lower[1] - x_lower[1]),
        )
        x_lower = next_lower
        if difference <= COMPARISON_ITER_TOL:
            break

    # 用普通求根得到显示用近似值；区域定位只使用上面的严格下界。
    def comparison_residual(x):
        return comparison_map_float(x, a_cmp_lower, p) - np.asarray(x)

    approx_solution = root(comparison_residual, np.asarray(x_lower, dtype=float))
    if approx_solution.success and np.all(approx_solution.x > 0.0):
        x_approx = np.asarray(approx_solution.x, dtype=float)
    else:
        x_approx = np.asarray(x_lower, dtype=float)

    return {
        "x_minus_lower": np.asarray(x_lower, dtype=float),
        "x_minus_approx": x_approx,
        "迭代次数": int(iterations),
        "初始下解_epsilon": float(epsilon),
        "初始下解": subsolution,
        "下界构造成功": True,
    }


# =============================================================================
# 5. Appendix C 解析约化 Jacobian 与有限差分
# =============================================================================

def reduced_quantities(x, p):
    """计算 H(x)、内层固定点、地理有效感染率 overline{x}、路线风险和感染压力。"""
    x = np.asarray(x, dtype=float)
    y, iterations, fp_residual, converged = solve_inner_fixed_point(x, p)
    if not converged:
        raise RuntimeError(
            f"内层移动固定点未收敛：x={x.tolist()}，残差={fp_residual:.3e}"
        )

    a, b = float(y[0]), float(y[1])
    z, d1, d2 = effective_prevalence(a, b, x, p)
    theta = route_risk(z, p)
    lambda_vector = np.array([
        (1.0 - a) * p["beta1"] * z[0] + a * p["beta2"] * z[1],
        b * p["beta1"] * z[0] + (1.0 - b) * p["beta2"] * z[1],
    ], dtype=float)
    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    h = gamma * x - (1.0 - x) * lambda_vector

    return {
        "x": x, "a": a, "b": b, "y": y, "z": z,
        "D1": d1, "D2": d2, "theta": theta,
        "lambda": lambda_vector, "H": h,
        "inner_iterations": iterations,
        "inner_residual": fp_residual,
    }


def analytic_reduced_jacobian(x, p):
    """按 Appendix C.1-C.4 的公式计算包含隐式移动反馈的约化 Jacobian。"""
    q = reduced_quantities(x, p)
    x = q["x"]
    a, b = q["a"], q["b"]
    z1, z2 = float(q["z"][0]), float(q["z"][1])
    d1, d2 = q["D1"], q["D2"]
    n1, n2 = p["N1"], p["N2"]

    # Appendix C.1：Z_x 和 Z_y。
    z_x = np.array([
        [(1.0 - a) * n1 / d1, b * n2 / d1],
        [a * n1 / d2, (1.0 - b) * n2 / d2],
    ], dtype=float)
    z_y = np.array([
        [
            n1 * n2 * b * (x[1] - x[0]) / d1 ** 2,
            n1 * n2 * (1.0 - a) * (x[1] - x[0]) / d1 ** 2,
        ],
        [
            n1 * n2 * (1.0 - b) * (x[0] - x[1]) / d2 ** 2,
            n1 * n2 * a * (x[0] - x[1]) / d2 ** 2,
        ],
    ], dtype=float)

    # Appendix C.2-C.3：W、M'、T_x 和 T_y。
    w, kp = p["omega"], p["KP"]
    risk_derivative = np.array([
        [w * phi_prime(z1, kp), (1.0 - w) * phi_prime(z2, kp)],
        [(1.0 - w) * phi_prime(z1, kp), w * phi_prime(z2, kp)],
    ], dtype=float)
    theta = q["theta"]
    m_prime = np.diag([
        mobility_response_prime(
            theta[0], p["q1"], p["eta1"], p["delta1"], p["alpha1"]
        ),
        mobility_response_prime(
            theta[1], p["q2"], p["eta2"], p["delta2"], p["alpha2"]
        ),
    ])
    t_x = m_prime @ risk_derivative @ z_x
    t_y = m_prime @ risk_derivative @ z_y

    implicit_matrix = np.eye(2) - t_y
    condition_number = float(np.linalg.cond(implicit_matrix))
    dy_dx = np.linalg.solve(implicit_matrix, t_x)
    dz_dx = z_x + z_y @ dy_dx

    # 见附录 C.2：感染压力矩阵 L 和 C_y。
    l_matrix = np.array([
        [(1.0 - a) * p["beta1"], a * p["beta2"]],
        [b * p["beta1"], (1.0 - b) * p["beta2"]],
    ], dtype=float)
    c_y = np.diag([
        p["beta2"] * z2 - p["beta1"] * z1,
        p["beta1"] * z1 - p["beta2"] * z2,
    ])
    d_lambda_dx = l_matrix @ dz_dx + c_y @ dy_dx

    gamma = np.array([p["gamma1"], p["gamma2"]], dtype=float)
    j_h = np.diag(gamma + q["lambda"]) - np.diag(1.0 - x) @ d_lambda_dx

    details = {
        **q, "Zx": z_x, "Zy": z_y, "W": risk_derivative,
        "M_prime": m_prime, "Tx": t_x, "Ty": t_y,
        "dy_dx": dy_dx, "dz_dx": dz_dx,
        "L_matrix": l_matrix, "Cy": c_y,
        "dlambda_dx": d_lambda_dx,
        "implicit_condition_number": condition_number,
    }
    return j_h, details


def finite_difference_jacobian(x, p, step=FD_STEP):
    """用中心有限差分独立计算 H 的 Jacobian。"""
    x = np.asarray(x, dtype=float)
    jacobian = np.zeros((2, 2), dtype=float)
    for j in range(2):
        h = min(step, 0.45 * x[j], 0.45 * (1.0 - x[j]))
        if h <= 0.0:
            raise ValueError("有限差分点必须位于开单位正方形内。")
        direction = np.zeros(2, dtype=float)
        direction[j] = h
        h_plus = reduced_quantities(x + direction, p)["H"]
        h_minus = reduced_quantities(x - direction, p)["H"]
        jacobian[:, j] = (h_plus - h_minus) / (2.0 * h)
    return jacobian


def principal_minors(jacobian):
    """计算二维 P-matrix 的三个主子式。"""
    return {
        "J11": float(jacobian[0, 0]),
        "J22": float(jacobian[1, 1]),
        "det": float(np.linalg.det(jacobian)),
    }


def is_p_matrix(jacobian, tolerance=0.0):
    """判断二维矩阵的三个主子式是否严格为正。"""
    minors = principal_minors(jacobian)
    return bool(
        minors["J11"] > tolerance
        and minors["J22"] > tolerance
        and minors["det"] > tolerance
    )


def validate_analytic_jacobian(p, scenario_name, beta_multiplier):
    """比较解析 Jacobian 与中心有限差分 Jacobian。"""
    rng = np.random.default_rng(RANDOM_SEED + int(round(beta_multiplier * 10000)))
    points = [
        np.array([0.17, 0.29]),
        np.array([0.43, 0.61]),
        np.array([0.78, 0.32]),
        np.array([0.25, 0.82]),
        np.array([0.86, 0.74]),
    ]
    for _ in range(FD_RANDOM_POINTS):
        points.append(rng.uniform(0.05, 0.95, size=2))

    rows = []
    for index, x in enumerate(points, start=1):
        analytic, details = analytic_reduced_jacobian(x, p)
        numeric = finite_difference_jacobian(x, p)
        error = float(np.max(np.abs(analytic - numeric)))
        rows.append({
            "情景": scenario_name,
            "传播率倍数": beta_multiplier,
            "检验点编号": index,
            "x1": float(x[0]),
            "x2": float(x[1]),
            "解析与有限差分最大误差": error,
            "J11误差": float(abs(analytic[0, 0] - numeric[0, 0])),
            "J12误差": float(abs(analytic[0, 1] - numeric[0, 1])),
            "J21误差": float(abs(analytic[1, 0] - numeric[1, 0])),
            "J22误差": float(abs(analytic[1, 1] - numeric[1, 1])),
            "隐式矩阵条件数": details["implicit_condition_number"],
            "是否通过": bool(error <= FD_ACCEPT_TOL),
        })
    return rows


# =============================================================================
# 6. 区间 Jacobian：在一个感染率盒上包络全部导数
# =============================================================================

def interval_jacobian_on_box(x1_lo, x1_hi, x2_lo, x2_hi, p):
    """对感染率盒 X 计算 J_H(X) 的区间包络。"""
    x1 = I(x1_lo, x1_hi)
    x2 = I(x2_lo, x2_hi)
    n1, n2 = I(p["N1"]), I(p["N2"])
    kp, w = I(p["KP"]), I(p["omega"])

    # 内部变量 z_i 表示论文符号 overline{x}_i，是 x_1、x_2 的凸组合，因此落在两坐标的共同包络内。
    z_min = min(x1_lo, x2_lo)
    z_max = max(x1_hi, x2_hi)

    # 由 theta_i∈[phi(z_min),phi(z_max)] 和 m_i 单调递减，得到 a(x)、b(x) 的区间。
    theta_min = phi(I(z_min), kp)
    theta_max = phi(I(z_max), kp)

    a_at_max = mobility_response_interval(
        theta_max, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    a_at_min = mobility_response_interval(
        theta_min, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
    )
    b_at_max = mobility_response_interval(
        theta_max, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )
    b_at_min = mobility_response_interval(
        theta_min, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
    )

    a = I(iv_lower_float(a_at_max), iv_upper_float(a_at_min))
    b = I(iv_lower_float(b_at_max), iv_upper_float(b_at_min))

    d1 = (1 - a) * n1 + b * n2
    d2 = a * n1 + (1 - b) * n2

    # 有效感染率的直接区间表达式，并与凸组合范围求交以减少依赖性过估计。
    z1_expr = ((1 - a) * n1 * x1 + b * n2 * x2) / d1
    z2_expr = (a * n1 * x1 + (1 - b) * n2 * x2) / d2
    z1_lo = max(z_min, iv_lower_float(z1_expr))
    z1_hi = min(z_max, iv_upper_float(z1_expr))
    z2_lo = max(z_min, iv_lower_float(z2_expr))
    z2_hi = min(z_max, iv_upper_float(z2_expr))
    if z1_lo > z1_hi:
        z1_lo, z1_hi = z_min, z_max
    if z2_lo > z2_hi:
        z2_lo, z2_hi = z_min, z_max
    z1, z2 = I(z1_lo, z1_hi), I(z2_lo, z2_hi)

    # Appendix C.1：Z_x 和 Z_y。
    z_x = [
        [(1 - a) * n1 / d1, b * n2 / d1],
        [a * n1 / d2, (1 - b) * n2 / d2],
    ]
    difference = x2 - x1
    z_y = [
        [
            n1 * n2 * b * difference / d1 ** 2,
            n1 * n2 * (1 - a) * difference / d1 ** 2,
        ],
        [
            n1 * n2 * (1 - b) * (-difference) / d2 ** 2,
            n1 * n2 * a * (-difference) / d2 ** 2,
        ],
    ]

    # Appendix C.2：W 和 M'。
    w_matrix = [
        [w * phi_prime(z1, kp), (1 - w) * phi_prime(z2, kp)],
        [(1 - w) * phi_prime(z1, kp), w * phi_prime(z2, kp)],
    ]
    theta12 = w * phi(z1, kp) + (1 - w) * phi(z2, kp)
    theta21 = (1 - w) * phi(z1, kp) + w * phi(z2, kp)
    m_prime = [
        [mobility_prime_interval(
            theta12, p["q1"], p["eta1"], p["delta1"], p["alpha1"]
        ), I(0)],
        [I(0), mobility_prime_interval(
            theta21, p["q2"], p["eta2"], p["delta2"], p["alpha2"]
        )],
    ]

    t_y = interval_matmul(interval_matmul(m_prime, w_matrix), z_y)
    t_x = interval_matmul(interval_matmul(m_prime, w_matrix), z_x)

    identity_minus_ty = [
        [I(1) - t_y[0][0], -t_y[0][1]],
        [-t_y[1][0], I(1) - t_y[1][1]],
    ]
    inverse, determinant_i_minus_ty = interval_inverse_2x2(identity_minus_ty)
    if inverse is None:
        return None

    dy_dx = interval_matmul(inverse, t_x)
    dz_dx = interval_matadd(z_x, interval_matmul(z_y, dy_dx))

    # 见附录 C.2：L、C_y、D_x lambda 和 J_H。
    beta1, beta2 = I(p["beta1"]), I(p["beta2"])
    l_matrix = [
        [(1 - a) * beta1, a * beta2],
        [b * beta1, (1 - b) * beta2],
    ]
    c_y = [
        [beta2 * z2 - beta1 * z1, I(0)],
        [I(0), beta1 * z1 - beta2 * z2],
    ]
    d_lambda_dx = interval_matadd(
        interval_matmul(l_matrix, dz_dx),
        interval_matmul(c_y, dy_dx),
    )

    lambda1 = l_matrix[0][0] * z1 + l_matrix[0][1] * z2
    lambda2 = l_matrix[1][0] * z1 + l_matrix[1][1] * z2
    gamma1, gamma2 = I(p["gamma1"]), I(p["gamma2"])

    j11 = gamma1 + lambda1 - (I(1) - x1) * d_lambda_dx[0][0]
    j12 = -(I(1) - x1) * d_lambda_dx[0][1]
    j21 = -(I(1) - x2) * d_lambda_dx[1][0]
    j22 = gamma2 + lambda2 - (I(1) - x2) * d_lambda_dx[1][1]
    determinant_j = j11 * j22 - j12 * j21

    return {
        "J11": j11,
        "J22": j22,
        "det": determinant_j,
        "J12": j12,
        "J21": j21,
        "det_I_minus_Ty": determinant_i_minus_ty,
        "a_interval": a,
        "b_interval": b,
        "z1_interval": z1,
        "z2_interval": z2,
    }


def certify_regional_p_matrix(p, x_lower, scenario_name):
    """用区间分支定界验证 Omega_safe 上的三个 P-matrix 主子式。"""
    initial_box = (
        float(x_lower[0]), 1.0,
        float(x_lower[1]), 1.0,
    )
    stack = [(initial_box, 0)]
    processed = 0
    certified_rows = []
    unresolved_rows = []
    maximum_depth = 0
    counterexample = None
    status = "待验证"

    while stack and processed < REGION_CERT_MAX_BOXES:
        box, depth = stack.pop()
        processed += 1
        maximum_depth = max(maximum_depth, depth)
        x1_lo, x1_hi, x2_lo, x2_hi = box

        enclosure = interval_jacobian_on_box(
            x1_lo, x1_hi, x2_lo, x2_hi, p
        )

        if enclosure is not None:
            names = ["J11", "J22", "det"]
            lower_values = [iv_lower_float(enclosure[name]) for name in names]
            upper_values = [iv_upper_float(enclosure[name]) for name in names]

            if all(value > REGION_CERT_POSITIVE_MARGIN for value in lower_values):
                certified_rows.append({
                    "情景": scenario_name,
                    "x1下界": x1_lo,
                    "x1上界": x1_hi,
                    "x2下界": x2_lo,
                    "x2上界": x2_hi,
                    "J11严格下界": lower_values[0],
                    "J22严格下界": lower_values[1],
                    "行列式严格下界": lower_values[2],
                    "盒深度": depth,
                    "盒状态": "已认证严格为正",
                })
                continue

            # 若区间上端点已经不大于零，则该盒内不可能满足 P-matrix 条件。
            bad_index = next(
                (i for i, value in enumerate(upper_values) if value <= 0.0),
                None,
            )
            if bad_index is not None:
                counterexample = {
                    "盒": box,
                    "失败主子式": names[bad_index],
                    "区间下界": lower_values[bad_index],
                    "区间上界": upper_values[bad_index],
                    "说明": "该子盒的相应主子式区间上界不大于零。",
                }
                status = "发现严格反例盒"
                break

        # 区间过估计时，先检查盒中心；中心点失败本身即可否定区域 P-matrix。
        center = np.array([
            0.5 * (x1_lo + x1_hi),
            0.5 * (x2_lo + x2_hi),
        ], dtype=float)
        try:
            center_jac, _ = analytic_reduced_jacobian(center, p)
            center_minors = principal_minors(center_jac)
            if not is_p_matrix(center_jac, tolerance=0.0):
                counterexample = {
                    "盒": box,
                    "反例点": center.tolist(),
                    "J11": center_minors["J11"],
                    "J22": center_minors["J22"],
                    "行列式": center_minors["det"],
                    "说明": "盒中心的双精度解析 Jacobian 已发现非正主子式；需进一步高精度复核。",
                }
                status = "发现数值反例点"
                break
        except Exception:
            pass

        if depth >= REGION_CERT_MAX_DEPTH:
            unresolved_rows.append({
                "情景": scenario_name,
                "x1下界": x1_lo,
                "x1上界": x1_hi,
                "x2下界": x2_lo,
                "x2上界": x2_hi,
                "盒深度": depth,
                "盒状态": "达到最大深度仍未认证",
            })
            continue

        width1 = x1_hi - x1_lo
        width2 = x2_hi - x2_lo
        if width1 >= width2:
            middle = 0.5 * (x1_lo + x1_hi)
            if middle <= x1_lo or middle >= x1_hi:
                unresolved_rows.append({
                    "情景": scenario_name,
                    "x1下界": x1_lo, "x1上界": x1_hi,
                    "x2下界": x2_lo, "x2上界": x2_hi,
                    "盒深度": depth, "盒状态": "浮点精度不足，无法继续二分",
                })
                continue
            stack.append(((x1_lo, middle, x2_lo, x2_hi), depth + 1))
            stack.append(((middle, x1_hi, x2_lo, x2_hi), depth + 1))
        else:
            middle = 0.5 * (x2_lo + x2_hi)
            if middle <= x2_lo or middle >= x2_hi:
                unresolved_rows.append({
                    "情景": scenario_name,
                    "x1下界": x1_lo, "x1上界": x1_hi,
                    "x2下界": x2_lo, "x2上界": x2_hi,
                    "盒深度": depth, "盒状态": "浮点精度不足，无法继续二分",
                })
                continue
            stack.append(((x1_lo, x1_hi, x2_lo, middle), depth + 1))
            stack.append(((x1_lo, x1_hi, middle, x2_hi), depth + 1))

    if status == "待验证":
        if stack:
            for box, depth in stack:
                unresolved_rows.append({
                    "情景": scenario_name,
                    "x1下界": box[0], "x1上界": box[1],
                    "x2下界": box[2], "x2上界": box[3],
                    "盒深度": depth, "盒状态": "达到最大盒数仍未处理",
                })
        if unresolved_rows:
            status = "未能完成连续区域认证"
        else:
            status = "严格认证通过"

    all_certified = bool(status == "严格认证通过")
    if all_certified and certified_rows:
        min_j11 = min(row["J11严格下界"] for row in certified_rows)
        min_j22 = min(row["J22严格下界"] for row in certified_rows)
        min_det = min(row["行列式严格下界"] for row in certified_rows)
    else:
        min_j11 = min_j22 = min_det = None

    summary = {
        "情景": scenario_name,
        "区域x1下界": float(x_lower[0]),
        "区域x2下界": float(x_lower[1]),
        "区域x1上界": 1.0,
        "区域x2上界": 1.0,
        "认证状态": status,
        "是否严格认证通过": all_certified,
        "已认证子盒数": len(certified_rows),
        "未认证子盒数": len(unresolved_rows),
        "处理子盒总数": processed,
        "最大二分深度": maximum_depth,
        "全区域J11严格下界": min_j11,
        "全区域J22严格下界": min_j22,
        "全区域行列式严格下界": min_det,
        "反例信息": json.dumps(counterexample, ensure_ascii=False)
        if counterexample else "无",
    }
    return summary, certified_rows, unresolved_rows, counterexample


# =============================================================================
# 7. DFE 兼容性、全域抽样和地方病根求解
# =============================================================================

def dfe_compatibility_diagnostic(p, metrics):
    """检查 J_H(0)=D_gamma-A0 及 DFE 处 P-matrix 性质。"""
    j0 = metrics["Dgamma"] - metrics["A0"]
    minors = principal_minors(j0)
    dfe_p = is_p_matrix(j0, tolerance=0.0)
    return {
        "R0": metrics["R0"],
        "DFE_J11": minors["J11"],
        "DFE_J22": minors["J22"],
        "DFE_det": minors["det"],
        "DFE_is_P_matrix": dfe_p,
        "R0_above_one": bool(metrics["R0"] > 1.0 + 1.0e-10),
        "supercritical_DFE_obstruction": bool(
            metrics["R0"] > 1.0 + 1.0e-10 and not dfe_p
        ),
        "Theorem3_3_condition": metrics["original_existence_condition"],
        "improved_comparison_existence":
            metrics["improved_comparison_existence_condition"],
        "A_lb_le_A0": metrics["A_lb_le_A0"],
    }


def scan_full_domain_samples(p, scenario_name, beta_multiplier):
    """对 (0,1)^2 进行有限网格和随机点诊断，不将其解释为连续证明。"""
    axis = np.linspace(DOMAIN_EPS, 1.0 - DOMAIN_EPS, FULL_DOMAIN_GRID_SIZE)
    j11_values, j22_values, det_values = [], [], []
    grid_failures = 0

    for x1 in axis:
        for x2 in axis:
            jac, _ = analytic_reduced_jacobian(np.array([x1, x2]), p)
            minors = principal_minors(jac)
            j11_values.append(minors["J11"])
            j22_values.append(minors["J22"])
            det_values.append(minors["det"])
            if not is_p_matrix(jac, tolerance=0.0):
                grid_failures += 1

    rng = np.random.default_rng(RANDOM_SEED + int(beta_multiplier * 100000))
    random_failures = 0
    for _ in range(FULL_DOMAIN_RANDOM_POINTS):
        x = rng.uniform(DOMAIN_EPS, 1.0 - DOMAIN_EPS, size=2)
        jac, _ = analytic_reduced_jacobian(x, p)
        if not is_p_matrix(jac, tolerance=0.0):
            random_failures += 1

    return {
        "情景": scenario_name,
        "传播率倍数": beta_multiplier,
        "网格每维点数": FULL_DOMAIN_GRID_SIZE,
        "网格总点数": FULL_DOMAIN_GRID_SIZE ** 2,
        "随机点数": FULL_DOMAIN_RANDOM_POINTS,
        "网格最小J11": float(min(j11_values)),
        "网格最小J22": float(min(j22_values)),
        "网格最小行列式": float(min(det_values)),
        "网格P矩阵失败点数": int(grid_failures),
        "随机P矩阵失败点数": int(random_failures),
        "有限样本全部通过": bool(grid_failures == 0 and random_failures == 0),
        "解释": "仅为有限样本诊断，不构成连续区域证明",
    }


def build_root_seeds():
    """生成 9×9 个规则初值及 8 个非对称初值，共 89 个。"""
    seeds = []
    for x1 in ROOT_SEED_LEVELS:
        for x2 in ROOT_SEED_LEVELS:
            seeds.append([float(x1), float(x2)])
    seeds.extend(EXTRA_ROOT_SEEDS)
    return seeds


def reconstruct_full_equilibrium(x, p):
    """由约化正根重构六维平衡点并计算原六维系统残差。"""
    reduced = reduced_quantities(x, p)
    a_fp, b_fp = reduced["a"], reduced["b"]
    z_fp = reduced["z"]
    theta12, theta21 = reduced["theta"]

    f1 = (p["alpha1"] * p["eta1"] * theta12 /
          (p["delta1"] + p["alpha1"] * p["eta1"] * theta12))
    f2 = (p["alpha2"] * p["eta2"] * theta21 /
          (p["delta2"] + p["alpha2"] * p["eta2"] * theta21))

    theta_state = route_risk(z_fp, p)
    r12 = p["eta1"] * (1.0 - f1) * theta_state[0]
    r21 = p["eta2"] * (1.0 - f2) * theta_state[1]
    a_state = p["q1"] * (1.0 - r12)
    b_state = p["q2"] * (1.0 - r21)

    z_state, _, _ = effective_prevalence(a_state, b_state, x, p)
    lambda_state = np.array([
        (1.0 - a_state) * p["beta1"] * z_state[0]
        + a_state * p["beta2"] * z_state[1],
        b_state * p["beta1"] * z_state[0]
        + (1.0 - b_state) * p["beta2"] * z_state[1],
    ], dtype=float)

    dx = ((1.0 - x) * lambda_state
          - np.array([p["gamma1"], p["gamma2"]]) * x)
    # 平衡时 P_i=z_i；这里按 dot P_i=sigma_i(z_i-P_i) 计算残差。
    dp_state = np.array([p["sigma1"], p["sigma2"]]) * (z_state - z_fp)
    df_state = np.array([
        p["alpha1"] * p["eta1"] * (1.0 - f1) * theta_state[0]
        - p["delta1"] * f1,
        p["alpha2"] * p["eta2"] * (1.0 - f2) * theta_state[1]
        - p["delta2"] * f2,
    ], dtype=float)
    full_rhs = np.concatenate([dx, dp_state, df_state])

    jacobian, _ = analytic_reduced_jacobian(x, p)
    minors = principal_minors(jacobian)
    state = np.array([x[0], x[1], z_fp[0], z_fp[1], f1, f2])

    return {
        "x1": float(x[0]), "x2": float(x[1]),
        "xbar1": float(z_state[0]), "xbar2": float(z_state[1]),
        "P1": float(z_fp[0]), "P2": float(z_fp[1]),
        "F1": float(f1), "F2": float(f2),
        "a_fixed_point": float(a_fp), "b_fixed_point": float(b_fp),
        "a_reconstructed": float(a_state), "b_reconstructed": float(b_state),
        "lambda1": float(lambda_state[0]), "lambda2": float(lambda_state[1]),
        "约化方程残差无穷范数": float(np.linalg.norm(reduced["H"], ord=np.inf)),
        "六维ODE残差无穷范数": float(np.linalg.norm(full_rhs, ord=np.inf)),
        "移动比例重构误差": float(max(abs(a_fp-a_state), abs(b_fp-b_state))),
        "状态最小值": float(np.min(state)),
        "状态最大值": float(np.max(state)),
        "生物学可行": bool(np.min(state) >= -1.0e-10 and np.max(state) <= 1.0+1.0e-10),
        "平衡点J11": minors["J11"],
        "平衡点J22": minors["J22"],
        "平衡点行列式": minors["det"],
        "平衡点处局部P矩阵": is_p_matrix(jacobian, tolerance=0.0),
        "内层固定点残差": float(reduced["inner_residual"]),
        "内层固定点迭代次数": int(reduced["inner_iterations"]),
    }


def find_endemic_roots(p, scenario_name, beta_multiplier):
    """使用 89 个初值求解 H(x)=0，并对检测到的正根去重。"""
    lower = np.array([1.0e-10, 1.0e-10], dtype=float)
    upper = np.array([1.0 - 1.0e-10, 1.0 - 1.0e-10], dtype=float)
    roots = []
    diagnostics = []

    def residual_function(x):
        return reduced_quantities(x, p)["H"]

    for seed_id, seed in enumerate(build_root_seeds(), start=1):
        x0 = np.clip(np.asarray(seed, dtype=float), lower + 1.0e-12,
                      upper - 1.0e-12)
        try:
            solution = least_squares(
                residual_function,
                x0=x0,
                bounds=(lower, upper),
                method="trf",
                xtol=1.0e-13,
                ftol=1.0e-13,
                gtol=1.0e-13,
                max_nfev=ROOT_MAX_NFEV,
            )
            candidate = np.asarray(solution.x, dtype=float)
            residual = float(np.linalg.norm(residual_function(candidate),
                                             ord=np.inf))
            positive = bool(
                np.min(candidate) > POSITIVE_ROOT_THRESHOLD
                and np.max(candidate) < 1.0 - POSITIVE_ROOT_THRESHOLD
            )
            accepted = bool(positive and residual <= OUTER_ROOT_TOL)
            is_new = False
            if accepted:
                is_new = all(
                    np.linalg.norm(candidate - old, ord=np.inf) > ROOT_DEDUP_TOL
                    for old in roots
                )
                if is_new:
                    roots.append(candidate.copy())

            diagnostics.append({
                "情景": scenario_name,
                "传播率倍数": beta_multiplier,
                "初值编号": seed_id,
                "初始x1": float(x0[0]),
                "初始x2": float(x0[1]),
                "候选x1": float(candidate[0]),
                "候选x2": float(candidate[1]),
                "残差无穷范数": residual,
                "求解器是否成功": bool(solution.success),
                "候选是否严格为正": positive,
                "是否接受为正根": accepted,
                "是否为新根": bool(is_new),
                "函数评估次数": int(solution.nfev),
                "求解器状态": int(solution.status),
                "求解器说明": {
                    1: "满足梯度容差，求解器正常停止",
                    2: "满足目标函数变化容差，求解器正常停止",
                    3: "满足变量步长容差，求解器正常停止",
                    4: "同时满足目标函数和变量步长容差，求解器正常停止",
                    0: "达到最大函数评估次数，需结合残差判断",
                }.get(int(solution.status), "求解器停止，需结合残差判断"),
            })
        except Exception as exc:
            diagnostics.append({
                "情景": scenario_name,
                "传播率倍数": beta_multiplier,
                "初值编号": seed_id,
                "初始x1": float(x0[0]),
                "初始x2": float(x0[1]),
                "候选x1": None,
                "候选x2": None,
                "残差无穷范数": None,
                "求解器是否成功": False,
                "候选是否严格为正": False,
                "是否接受为正根": False,
                "是否为新根": False,
                "函数评估次数": 0,
                "求解器状态": -999,
                "求解器说明": "求解过程中发生异常，该初值未能得到可接受的正根",
            })

    equilibria = []
    for root_id, candidate in enumerate(roots, start=1):
        equilibrium = reconstruct_full_equilibrium(candidate, p)
        equilibrium["情景"] = scenario_name
        equilibrium["根编号"] = root_id
        equilibrium["传播率倍数"] = beta_multiplier
        equilibria.append(equilibrium)

    return equilibria, diagnostics


# =============================================================================
# 8. 参数扫描、单情景分析与结果汇总
# =============================================================================

def scan_beta_parameter(base, baseline_comparison, baseline_metrics):
    """扫描共同传播率倍数，比较 R0、原 mu 和改进 mu 的阈值。"""
    rows = []
    base_r0 = baseline_metrics["R0"]
    base_mu_lb = baseline_metrics["mu_lb_lower"]
    base_mu_cmp = baseline_comparison["mu_cmp_lower"]
    critical_r0 = 1.0 / base_r0
    critical_lb = 1.0 / base_mu_lb
    critical_cmp = 1.0 / base_mu_cmp

    for multiplier in np.linspace(0.30, 1.20, 451):
        p = dict(base)
        p["beta1"] *= float(multiplier)
        p["beta2"] *= float(multiplier)
        a0, dgamma, r0 = compute_dfe_matrix(p)
        mu_lb = float(multiplier * base_mu_lb)
        mu_cmp = float(multiplier * base_mu_cmp)
        j0 = dgamma - a0
        minors = principal_minors(j0)
        rows.append({
            "共同传播率倍数": float(multiplier),
            "基本再生数R0": float(r0),
            "原比较指标mu_lb": mu_lb,
            "改进比较指标mu_cmp严格下界": mu_cmp,
            "DFE处J11": minors["J11"],
            "DFE处J22": minors["J22"],
            "DFE处行列式": minors["det"],
            "DFE是否为P矩阵": is_p_matrix(j0, tolerance=0.0),
            "原存在充分条件": bool(mu_lb > 1.0 and baseline_metrics["L"] < 1.0),
            "改进比较存在充分条件": bool(mu_cmp > 1.0 and baseline_metrics["L"] < 1.0),
        })

    thresholds = {
        "R0等于1的传播率倍数": float(critical_r0),
        "原比较条件的传播率倍数阈值": float(critical_lb),
        "改进比较下界条件的传播率倍数阈值": float(critical_cmp),
    }
    return rows, thresholds


def run_scenario(scenario):
    """执行一个情景的矩阵构造、比较平衡点、区间认证和数值核验。"""
    scenario_name = scenario["名称"]
    beta_multiplier = float(scenario["倍数"])
    p = dict(BASE_PARAMS)
    p["beta1"] *= beta_multiplier
    p["beta2"] *= beta_multiplier
    validate_parameters(p)

    log(f"\n开始情景：{scenario_name}，共同传播率倍数={beta_multiplier:.3f}")

    # 第一步：计算原模型阈值与新比较矩阵。
    comparison = compute_comparison_matrix(p)
    metrics = compute_threshold_metrics(p, comparison)
    dfe_check = dfe_compatibility_diagnostic(p, metrics)

    log(
        f"  R0={metrics['R0']:.10f}，原mu_lb={metrics['mu_lb_lower']:.10f}，"
        f"改进mu_cmp下界={comparison['mu_cmp_lower']:.10f}，L={metrics['L']:.10f}"
    )

    # 第二步：若改进比较矩阵的严格谱半径下界大于1，则构造先验区域。
    comparison_root = None
    certificate = None
    certified_box_rows = []
    unresolved_box_rows = []
    counterexample = None

    if metrics["improved_comparison_existence_condition"]:
        comparison_root = comparison_equilibrium_lower_bound(
            comparison["A_cmp_lower"], comparison["mu_cmp_lower"], p
        )
        x_lower = comparison_root["x_minus_lower"]
        certificate, certified_box_rows, unresolved_box_rows, counterexample = (
            certify_regional_p_matrix(p, x_lower, scenario_name)
        )
        log(
            f"  比较平衡点严格下界：({x_lower[0]:.10f}, {x_lower[1]:.10f})；"
            f"区域认证状态：{certificate['认证状态']}；"
            f"处理子盒数={certificate['处理子盒总数']}"
        )
    else:
        log("  改进比较谱半径下界未超过1，不能由该比较系统构造正的先验下界区域。")

    # 第三步：全域网格和随机点只作诊断，不作连续区域证明。
    full_domain_summary = scan_full_domain_samples(
        p, scenario_name, beta_multiplier
    )

    # 第四步：解析 Jacobian 与中心有限差分独立核验。
    fd_rows = validate_analytic_jacobian(p, scenario_name, beta_multiplier)

    # 第五步：多初值求根并重构六维平衡状态。
    equilibria, root_diagnostics = find_endemic_roots(
        p, scenario_name, beta_multiplier
    )

    # 第六步：核验所有数值正根是否位于安全先验区域内。
    if comparison_root is not None:
        x_lower = comparison_root["x_minus_lower"]
        all_roots_in_region = all(
            eq["x1"] >= x_lower[0] - 1.0e-9
            and eq["x2"] >= x_lower[1] - 1.0e-9
            for eq in equilibria
        )
    else:
        all_roots_in_region = None

    max_h_residual = max(
        (eq["约化方程残差无穷范数"] for eq in equilibria), default=None
    )
    max_full_residual = max(
        (eq["六维ODE残差无穷范数"] for eq in equilibria), default=None
    )
    all_roots_local_p = bool(
        all(eq["平衡点处局部P矩阵"] for eq in equilibria)
    ) if equilibria else None

    if certificate is not None and certificate["是否严格认证通过"] and len(equilibria) == 1:
        scenario_classification = "A类：比较定位与区域 P-matrix 严格认证均通过"
    elif metrics["improved_comparison_existence_condition"]:
        scenario_classification = "B类：比较定位条件通过，区域 P-matrix 唯一性待核"
    elif len(equilibria) >= 1:
        scenario_classification = "C类：数值发现正地方病平衡点，比较定位条件未通过；存在性按 R0 判定"
    else:
        scenario_classification = "D类：当前多初值求根未检测到正地方病平衡点（不构成不存在性证明）"

    if certificate is not None and certificate["是否严格认证通过"] and len(equilibria) == 1:
        uniqueness_interpretation = "比较定位、内层收缩及区域 P 矩阵条件成立：恰有一个正地方病平衡点"
    elif certificate is not None and certificate["是否严格认证通过"] and len(equilibria) == 0:
        uniqueness_interpretation = "条件认证给出唯一正平衡点；需独立排查多初值求解未找到根的原因"
    elif certificate is not None:
        uniqueness_interpretation = "比较定位条件通过，但区域 P 矩阵待核"
    elif len(equilibria) == 1:
        uniqueness_interpretation = "数值检测到一个正根，但改进比较条件未通过，不能由本定理证明唯一性"
    elif len(equilibria) > 1:
        uniqueness_interpretation = "数值检测到多个正根，需进一步检查模型或求根结果"
    else:
        uniqueness_interpretation = "未检测到正根，且当前比较充分条件未通过"

    summary = {
        "情景": scenario_name,
        "共同传播率倍数": beta_multiplier,
        "基本再生数R0": metrics["R0"],
        "内层收缩常数L": metrics["L"],
        "原比较谱半径下界mu_lb": metrics["mu_lb_lower"],
        "改进比较谱半径数值近似mu_cmp_num": comparison["mu_cmp_num"],
        "改进比较谱半径认证下界mu_cmp_cert": comparison["mu_cmp_cert"],
        "改进比较谱半径认证上界mu_cmp_upper": comparison["mu_cmp_upper"],
        "情景分类": scenario_classification,
        "原Theorem3.3存在条件": metrics["original_existence_condition"],
        "改进比较存在条件": metrics["improved_comparison_existence_condition"],
        "A_cmp最小值分支定界达到精度": comparison["A_cmp_minimization_converged"],
        "A_cmp与A_lb下界一致性": comparison["A_cmp_ge_A_lb"],
        "DFE是否为P矩阵": dfe_check["DFE_is_P_matrix"],
        "DFE处行列式": dfe_check["DFE_det"],
        "全域网格最小J11": full_domain_summary["网格最小J11"],
        "全域网格最小J22": full_domain_summary["网格最小J22"],
        "全域网格最小行列式": full_domain_summary["网格最小行列式"],
        "全域有限样本全部通过": full_domain_summary["有限样本全部通过"],
        "检测到的正根数量": len(equilibria),
        "最大约化残差": max_h_residual,
        "最大六维ODE残差": max_full_residual,
        "所有数值根均在安全区域内": all_roots_in_region,
        "所有数值根处局部P矩阵": all_roots_local_p,
        "区域认证状态": certificate["认证状态"] if certificate else "不适用",
        "区域P矩阵严格认证通过":
            certificate["是否严格认证通过"] if certificate else False,
        "区域J11严格下界": certificate["全区域J11严格下界"] if certificate else None,
        "区域J22严格下界": certificate["全区域J22严格下界"] if certificate else None,
        "区域行列式严格下界": certificate["全区域行列式严格下界"] if certificate else None,
        "最大解析与有限差分误差": max(row["解析与有限差分最大误差"] for row in fd_rows),
        "解析Jacobian有限差分全部通过": all(row["是否通过"] for row in fd_rows),
        "唯一性解释": uniqueness_interpretation,
    }

    comparison_rows = []
    for i in range(2):
        for j in range(2):
            entry = comparison["entry_results"][i][j]
            comparison_rows.append({
                "情景": scenario_name,
                "传播率倍数": beta_multiplier,
                "矩阵元素": f"A_cmp[{i+1},{j+1}]",
                "A_cmp数值近似": comparison["A_cmp_num"][i, j],
                "A_cmp认证下界": comparison["A_cmp_cert"][i, j],
                "A_cmp认证上界": comparison["A_cmp_upper"][i, j],
                "原A_lb严格下界": comparison["A_lb_lower"][i, j],
                "最小值区间宽度": entry["区间宽度"],
                "分支定界盒数": entry["分支盒数"],
                "是否达到设定精度": entry["达到设定精度"],
            })

    return {
        "scenario": scenario_name,
        "beta_multiplier": beta_multiplier,
        "p": p,
        "metrics": metrics,
        "comparison": comparison,
        "dfe": dfe_check,
        "comparison_root": comparison_root,
        "certificate": certificate,
        "certified_box_rows": certified_box_rows,
        "unresolved_box_rows": unresolved_box_rows,
        "counterexample": counterexample,
        "full_domain": full_domain_summary,
        "fd_rows": fd_rows,
        "equilibria": equilibria,
        "root_diagnostics": root_diagnostics,
        "comparison_rows": comparison_rows,
        "summary": summary,
    }


# =============================================================================
# 9. 绘图：DFE 障碍、区域认证余量和比较区域
# =============================================================================


def generate_figures(output_dir, beta_rows, scenario_results, active_font):
    """
    Figure 2：比较存在阈值、A_cmp改进和区域P-matrix严格余量。
    Figure 3：基准参数下的先验区域 Omega_safe 与原模型地方病平衡点。
    """
    saved = []

    # ---------------- Figure 2: 三个互相支撑的面板 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.65))

    # Panel A：mu_lb 与 mu_cmp_cert 随共同传播率倍数变化。
    ax = axes[0]
    c = np.array([row["共同传播率倍数"] for row in beta_rows], dtype=float)
    mu_lb = np.array([row["原比较指标mu_lb"] for row in beta_rows], dtype=float)
    mu_cmp = np.array([row["改进比较指标mu_cmp严格下界"] for row in beta_rows], dtype=float)
    ax.plot(c, mu_lb, marker="o", markevery=60, markersize=3.0,
            label=r"$\mu_0$")
    ax.plot(c, mu_cmp, marker="s", markevery=60, markersize=3.0,
            label=r"$\mu_{\mathrm{cmp}}^{\mathrm{cert}}$")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9,
               label="Comparison index = 1")
    base_row = min(beta_rows, key=lambda row: abs(row["共同传播率倍数"] - 1.0))
    c_lb = 1.0 / base_row["原比较指标mu_lb"]
    c_cmp = 1.0 / base_row["改进比较指标mu_cmp严格下界"]
    ax.axvline(c_lb, color="gray", linestyle=":", linewidth=1.0,
               label=r"$c_{\beta,0}^{\mathrm{crit}}$")
    ax.axvline(c_cmp, color="gray", linestyle="-.", linewidth=1.0,
               label=r"$c_{\beta,\mathrm{cmp}}^{\mathrm{crit}}$")
    ax.set_xlabel(r"Transmission multiplier $c_\beta$")
    ax.set_ylabel("Comparison spectral radius")
    ax.set_title("(A) Comparison localization")
    ax.grid(linewidth=0.4)
    ax.legend(frameon=False, fontsize=7)

    # Panel B：基准参数下原始矩阵与改进矩阵逐元素对比。
    ax = axes[1]
    baseline = next(
        (r for r in scenario_results if abs(r["beta_multiplier"] - 1.0) < 1e-12),
        None,
    )
    if baseline is not None:
        a_lb = baseline["comparison"]["A_lb_lower"].reshape(-1)
        a_cmp = baseline["comparison"]["A_cmp_cert"].reshape(-1)
        labels = [r"$A_{11}$", r"$A_{12}$", r"$A_{21}$", r"$A_{22}$"]
        xpos = np.arange(4)
        width = 0.34
        ax.bar(xpos - width / 2, a_lb, width, label=r"$A_0$")
        ax.bar(xpos + width / 2, a_cmp, width, label=r"$A_{\mathrm{cmp}}^{\mathrm{cert}}$")
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Certified matrix entry")
        ax.set_title("(B) Baseline comparison bounds")
        ax.grid(axis="y", linewidth=0.4)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    else:
        ax.text(0.5, 0.5, "Baseline scenario unavailable",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    # Panel C：区域 P-matrix 严格认证的三个主子式下界。
    ax = axes[2]
    certified = [
        r for r in scenario_results
        if r["certificate"] is not None
        and r["certificate"]["是否严格认证通过"]
    ]
    if certified:
        cb = np.array([r["beta_multiplier"] for r in certified], dtype=float)
        j11 = np.array([r["certificate"]["全区域J11严格下界"] for r in certified])
        j22 = np.array([r["certificate"]["全区域J22严格下界"] for r in certified])
        det = np.array([r["certificate"]["全区域行列式严格下界"] for r in certified])
        ax.plot(cb, j11, marker="o", label=r"$J_{11}$ lower bound")
        ax.plot(cb, j22, marker="s", label=r"$J_{22}$ lower bound")
        ax.plot(cb, det, marker="^", label=r"$\det(J_H)$ lower bound")
        ax.set_yscale("log")
        ax.set_xlabel(r"Transmission multiplier $c_\beta$")
        ax.set_ylabel("Certified positive lower bound (log scale)")
        ax.set_title("(C) Regional $P$-matrix test")
        ax.grid(which="major", linewidth=0.45)
        ax.grid(which="minor", linewidth=0.18)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    else:
        ax.text(0.5, 0.5, "No certified endemic region",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    fig.suptitle("Comparison localization and regional uniqueness", y=0.99, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    saved += save_figure(fig, output_dir,
                         "comparison_p_matrix")

    # ---------------- Figure 3: 基准情景的保守先验区域 ----------------
    if baseline is not None and baseline["comparison_root"] is not None:
        xlow = baseline["comparison_root"]["x_minus_lower"]
        fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

        # 以虚线矩形表达 Omega_safe，避免 EPS 中透明填充的兼容性问题。
        rectangle_x = [xlow[0], 1.0, 1.0, xlow[0], xlow[0]]
        rectangle_y = [xlow[1], xlow[1], 1.0, 1.0, xlow[1]]
        ax.plot(rectangle_x, rectangle_y, linestyle="--", linewidth=1.5,
                label=r"$\Omega_{\mathrm{safe}}$")
        ax.scatter([xlow[0]], [xlow[1]], marker="s", s=55,
                   label=r"Certified lower corner $\mathbf{x}^{-}_{\mathrm{lower}}$")

        for idx, eq in enumerate(baseline["equilibria"]):
            ax.scatter([eq["x1"]], [eq["x2"]], marker="*", s=140,
                       edgecolors="black",
                       label="Original endemic equilibrium" if idx == 0 else None)

        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel(r"Resident prevalence $x_1$")
        ax.set_ylabel(r"Resident prevalence $x_2$")
        ax.set_title("A priori localization of endemic equilibria")
        ax.grid(linewidth=0.4)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        saved += save_figure(fig, output_dir,
                             "comparison_region")

    return saved


# =============================================================================
# 10. 中文参数记录与自动核验
# =============================================================================


def write_json_record(path, timestamp, active_font, scenario_results,
                      thresholds, checks, beta_rows):
    """写入完整精度的结构化 JSON，包含矩阵、根、认证盒和全部情景细节。"""
    data = {
        "experiment_name": "Experiment 2: Endemic Equilibrium Existence, Comparison Matrix, and Regional P-Matrix Uniqueness",
        "timestamp": timestamp,
        "model_conventions": {
            "resident_prevalence": "x_i",
            "geographical_effective_prevalence": "overline{x}_i",
            "risk_perception_equilibrium": "P_i*=overline{x}_i",
            "inner_mobility_fixed_point": "a=m_1(Theta_12), b=m_2(Theta_21)",
            "reduced_equilibrium_equations": "H_i(x)=gamma_i*x_i-(1-x_i)*lambda_i(x)=0",
            "comparison_matrix": "A_cmp_ij = min_(a,b in Q) [L(a,b)G(a,b)]_ij",
            "certified_comparison_matrix": "A_cmp_cert is a rigorous componentwise lower bound for A_cmp",
            "comparison_equilibrium": "gamma_i*x_i^-=(1-x_i^-)*(A_cmp_cert*x^-)_i",
            "a_priori_region": "Omega_safe=[x_minus_lower_1,1] x [x_minus_lower_2,1]",
            "regional_p_matrix": "J11>0, J22>0, det(J_H)>0 throughout Omega_safe",
            "implicit_mobility_derivative": "D_x(a,b)=(I-T_y)^(-1)T_x",
        },
        "baseline_parameters": BASE_PARAMS,
        "transmission_scenarios": SCENARIOS,
        "thresholds": thresholds,
        "numerical_settings": {
            "inner_fixed_point_tolerance": INNER_FP_TOL,
            "inner_fixed_point_max_iterations": INNER_FP_MAX_ITER,
            "outer_root_residual_tolerance": OUTER_ROOT_TOL,
            "root_initial_guess_count": len(build_root_seeds()),
            "finite_difference_step": FD_STEP,
            "finite_difference_acceptance_tolerance": FD_ACCEPT_TOL,
            "interval_decimal_precision": INTERVAL_DPS,
            "A_cmp_minimization_tolerance": A_CMP_MIN_TOL,
            "A_cmp_maximum_branch_boxes_per_entry": A_CMP_MAX_BOXES,
            "regional_certificate_maximum_boxes": REGION_CERT_MAX_BOXES,
            "regional_certificate_maximum_depth": REGION_CERT_MAX_DEPTH,
            "regional_certificate_positive_margin": REGION_CERT_POSITIVE_MARGIN,
            "full_domain_diagnostic_grid_per_dimension": FULL_DOMAIN_GRID_SIZE,
            "full_domain_random_diagnostic_points": FULL_DOMAIN_RANDOM_POINTS,
            "requested_plot_font": "Times New Roman",
            "active_plot_font": active_font,
            "plot_dpi": FIG_DPI,
        },
        "beta_parameter_scan_full_precision": beta_rows,
        "scenario_results_full_precision": scenario_results,
        "verification_checks": checks,
        "interpretation_boundaries": [
            "A_cmp_cert is a rigorous componentwise lower bound for the exact A_cmp; it is not mislabeled as the exact minimizer.",
            "R0>1 guarantees endemic-equilibrium existence. The comparison index above one provides a localization rectangle, and L<1 gives inner mobility uniqueness.",
            "The comparison equilibrium lower corner is constructed by interval lower-rounded monotone iteration.",
            "The interval branch-and-bound P-matrix certificate covers every sub-box of Omega_safe when and only when its status is strictly certified.",
            "A finite grid or random sample is diagnostic evidence only, not a continuum-wide proof.",
            "Finding one root by multistart is not a uniqueness proof.",
            "Regional P-matrix uniqueness does not imply six-dimensional local asymptotic stability.",
            "Failure of a sufficient comparison condition does not imply that the original system has no positive endemic equilibrium.",
        ],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "matplotlib": matplotlib.__version__,
            "mpmath": mp.__version__,
        },
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(json_safe(data), file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def write_parameter_text(path, timestamp, active_font, thresholds):
    """输出便于人工阅读的 TXT 参数记录。"""
    with open(path, "w", encoding="utf-8") as file:
        file.write("实验二：地方病平衡点存在性、比较矩阵与区域 P-matrix 严格验证\n")
        file.write("=" * 88 + "\n")
        file.write(f"Timestamp: {timestamp}\n")
        file.write("Model convention: x_i = resident prevalence; xbar_i = geographical effective prevalence; P_i*=xbar_i.\n\n")
        file.write("[Baseline parameters]\n")
        for key, value in BASE_PARAMS.items():
            file.write(f"{key} = {value:.17g}\n")
        file.write("\n[Transmission scenarios]\n")
        for scenario in SCENARIOS:
            file.write(f"{scenario['名称']}: c_beta = {scenario['倍数']:.17g}\n")
        file.write("\n[Derived threshold multipliers]\n")
        for key, value in thresholds.items():
            file.write(f"{key} = {value:.17g}\n")
        file.write("\n[Numerical settings]\n")
        settings = {
            "INNER_FP_TOL": INNER_FP_TOL,
            "INNER_FP_MAX_ITER": INNER_FP_MAX_ITER,
            "OUTER_ROOT_TOL": OUTER_ROOT_TOL,
            "A_CMP_MIN_TOL": A_CMP_MIN_TOL,
            "A_CMP_MAX_BOXES": A_CMP_MAX_BOXES,
            "INTERVAL_DPS": INTERVAL_DPS,
            "REGION_CERT_MAX_BOXES": REGION_CERT_MAX_BOXES,
            "REGION_CERT_MAX_DEPTH": REGION_CERT_MAX_DEPTH,
            "REGION_CERT_POSITIVE_MARGIN": REGION_CERT_POSITIVE_MARGIN,
            "COMPARISON_ITER_TOL": COMPARISON_ITER_TOL,
            "COMPARISON_ITER_MAX": COMPARISON_ITER_MAX,
            "FIG_DPI": FIG_DPI,
            "active_plot_font": active_font,
        }
        for key, value in settings.items():
            file.write(f"{key} = {value}\n")
        file.write("\n[Output policy]\n")
        file.write("Every run creates a new microsecond timestamp prefix; existing results are never overwritten.\n")
        file.write("Each figure is exported as PNG, EPS, and PDF. Raw tables are exported as CSV. Full precision results are saved in JSON.\n")


def write_summary_text(path, timestamp, scenario_results, checks_rows,
                       thresholds, max_fd_error):
    """写入一份简洁的实验结论与自动核验 TXT。"""
    with open(path, "w", encoding="utf-8") as file:
        file.write("Experiment 2 Summary: Endemic Equilibrium Existence and Uniqueness\n")
        file.write("=" * 88 + "\n")
        file.write(f"Timestamp: {timestamp}\n\n")
        file.write("[Threshold multipliers]\n")
        for key, value in thresholds.items():
            file.write(f"{key}: {value:.15g}\n")
        file.write("\n[Scenario results]\n")
        for result in scenario_results:
            s = result["summary"]
            file.write(
                f"{s['情景']} | c_beta={s['共同传播率倍数']:.6g} | "
                f"R0={s['基本再生数R0']:.12g} | "
                f"mu_lb={s['原比较谱半径下界mu_lb']:.12g} | "
                f"mu_cmp_cert={s['改进比较谱半径认证下界mu_cmp_cert']:.12g} | "
                f"L={s['内层收缩常数L']:.12g} | "
                f"positive_roots={s['检测到的正根数量']} | "
                f"regional_P_matrix={s['区域认证状态']} | "
                f"class={s['情景分类']}\n"
            )
        file.write("\n[Automatic verification]\n")
        for row in checks_rows:
            file.write(f"{'PASS' if row['是否通过'] else 'FAIL'} | {row['核验项目']}\n")
        passed = sum(bool(row["是否通过"]) for row in checks_rows)
        file.write(f"\nChecks passed: {passed}/{len(checks_rows)}\n")
        file.write(f"Maximum analytic-vs-FD Jacobian error: {max_fd_error:.6e}\n")
        file.write("\nInterpretation: numerical root finding alone is not an existence or uniqueness proof. Existence follows from R0>1. Regional uniqueness uses inner contraction, the certified comparison lower bound, and complete interval coverage of Omega_safe.\n")


def build_verification_checks(scenario_results, fd_rows):
    """汇总关键数学一致性检查。"""
    max_fd_error = max(
        (row["解析与有限差分最大误差"] for row in fd_rows), default=0.0
    )
    all_fd_pass = all(row["是否通过"] for row in fd_rows)

    all_inner_unique = all(
        result["metrics"]["L"] < 1.0 for result in scenario_results
    )
    all_a_cmp_ge_a_lb = all(
        result["comparison"]["A_cmp_ge_A_lb"] for result in scenario_results
    )
    all_a_cmp_brackets_valid = all(
        np.all(result["comparison"]["A_cmp_lower"]
               <= result["comparison"]["A_cmp_upper"] + 1.0e-12)
        for result in scenario_results
    )
    all_a_cmp_minimizations_converged = all(
        result["comparison"]["A_cmp_minimization_converged"]
        for result in scenario_results
    )
    all_mu_cmp_dominate_mu_lb = all(
        result["comparison"]["mu_cmp_cert"]
        >= result["comparison"]["mu_lb_lower"] - 1.0e-12
        for result in scenario_results
    )

    original_existence_results = [
        r for r in scenario_results
        if r["metrics"]["original_existence_condition"]
    ]
    improved_existence_results = [
        r for r in scenario_results
        if r["metrics"]["improved_comparison_existence_condition"]
    ]

    original_implies_r0 = all(
        r["metrics"]["R0"] > 1.0 for r in original_existence_results
    )
    improved_implies_r0 = all(
        r["metrics"]["R0"] > 1.0 for r in improved_existence_results
    )
    improved_roots_found = all(len(r["equilibria"]) >= 1
                               for r in improved_existence_results)

    all_equilibria = [eq for r in scenario_results for eq in r["equilibria"]]
    all_full_residuals = all(
        eq["六维ODE残差无穷范数"] <= 2.0e-8 for eq in all_equilibria
    )
    all_feasible = all(eq["生物学可行"] for eq in all_equilibria)
    all_local_p = all(eq["平衡点处局部P矩阵"] for eq in all_equilibria)

    regional_applicable = [
        r for r in scenario_results if r["certificate"] is not None
    ]
    all_regional_certified = all(
        r["certificate"]["是否严格认证通过"] for r in regional_applicable
    )
    all_roots_above_lower = all(
        r["summary"]["所有数值根均在安全区域内"] is True
        for r in regional_applicable
    )

    all_supercritical_dfe_obstruction = all(
        r["dfe"]["supercritical_DFE_obstruction"]
        for r in scenario_results if r["metrics"]["R0"] > 1.0 + 1.0e-10
    )
    no_old_condition_dfe_overlap = all(
        not (r["metrics"]["original_existence_condition"]
             and r["dfe"]["DFE_is_P_matrix"])
        for r in scenario_results
    )

    checks = [
        ("所有基准模型参数满足约束", True),
        ("所有情景的内层移动固定点收缩条件成立", all_inner_unique),
        ("区间比较矩阵下界逐元素不小于原A_lb下界", all_a_cmp_ge_a_lb),
        ("A_cmp的区间上下界关系正确", all_a_cmp_brackets_valid),
        ("四个A_cmp逐元素全局最小值均达到设定区间精度", all_a_cmp_minimizations_converged),
        ("改进比较谱半径认证下界不小于原比较谱半径下界", all_mu_cmp_dominate_mu_lb),
        ("显式辅助比较指标通过时，R0 大于 1", original_implies_r0),
        ("改进比较指标通过时，R0 大于 1", improved_implies_r0),
        ("所有比较定位通过的情景均检测到正根", improved_roots_found),
        ("Appendix C解析Jacobian通过有限差分核验", all_fd_pass),
        ("所有检测到的正根满足六维ODE平衡残差", all_full_residuals),
        ("所有检测到的平衡状态均满足生物学可行性", all_feasible),
        ("所有检测到的地方病根处局部P矩阵条件成立", all_local_p),
        ("所有适用情景的区域P矩阵区间认证均通过", all_regional_certified),
        ("所有适用情景的数值正根均高于比较平衡点下界", all_roots_above_lower),
        ("所有R0大于1的情景均存在DFE处P矩阵障碍", all_supercritical_dfe_obstruction),
        ("显式比较指标条件与无病点 P 矩阵条件不同时成立", no_old_condition_dfe_overlap),
    ]

    return [
        {"核验项目": name, "是否通过": bool(passed)}
        for name, passed in checks
    ], max_fd_error


# =============================================================================
# 11. 主程序：按阶段执行实验并保存所有中文结果
# =============================================================================


def main():
    global LOG_HANDLE

    timestamp = make_timestamp()
    script_dir = Path(__file__).resolve().parent
    # 默认保存在脚本目录/result；可通过环境变量覆盖，便于不同电脑或权限环境测试。
    output_root = Path(os.environ.get("EXPERIMENT_RESULT_ROOT", str(script_dir / "result")))
    output_dir = output_root / "experiment2_endemic_equilibrium_existence_uniqueness"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"experiment2_endemic_equilibrium_existence_uniqueness_{timestamp}"

    log_path = output_dir / f"{prefix}_run_log.txt"
    parameter_path = output_dir / f"{prefix}_parameters.txt"
    summary_path = output_dir / f"{prefix}_summary.txt"
    json_path = output_dir / f"{prefix}_results.json"
    LOG_HANDLE = open(log_path, "w", encoding="utf-8")

    start_clock = time.time()
    active_font = configure_plot_font()

    try:
        log("=" * 88)
        log("实验2：地方病平衡点存在性、比较矩阵与区域 P-matrix 严格验证")
        log(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log(f"结果目录：{output_dir}")
        log(f"区间运算精度：{INTERVAL_DPS} 位十进制数字")
        log(f"绘图字体：{active_font}")
        log("模型约定：x_i为居民感染率；xbar_i为地理有效感染率；P_i*=xbar_i。")
        log("重要说明：A_cmp_cert为A_cmp的严格逐元素下界；唯一性认证覆盖整个Omega_safe。")

        validate_parameters(BASE_PARAMS)
        baseline_comparison = compute_comparison_matrix(BASE_PARAMS)
        baseline_metrics = compute_threshold_metrics(BASE_PARAMS, baseline_comparison)

        log("\n[阶段1/7] 基准参数与比较矩阵")
        log(f"基准R0={baseline_metrics['R0']:.12f}")
        log(f"基准原mu_lb认证下界={baseline_metrics['mu_lb_lower']:.12f}")
        log(f"基准改进mu_cmp数值近似={baseline_comparison['mu_cmp_num']:.12f}")
        log(f"基准改进mu_cmp认证下界={baseline_comparison['mu_cmp_cert']:.12f}")
        log(f"基准改进mu_cmp认证上界={baseline_comparison['mu_cmp_upper']:.12f}")
        log(f"基准内层收缩常数L={baseline_metrics['L']:.12f}")
        log("基准A_lb严格下界矩阵：")
        log(str(baseline_comparison["A_lb_lower"]))
        log("基准A_cmp数值近似矩阵：")
        log(str(baseline_comparison["A_cmp_num"]))
        log("基准A_cmp严格认证下界矩阵：")
        log(str(baseline_comparison["A_cmp_cert"]))

        log("\n[阶段2/7] 共同传播率阈值扫描")
        beta_rows, thresholds = scan_beta_parameter(
            BASE_PARAMS, baseline_comparison, baseline_metrics
        )
        log(f"R0=1对应传播率倍数：{thresholds['R0等于1的传播率倍数']:.12f}")
        log(f"原mu_lb=1对应传播率倍数：{thresholds['原比较条件的传播率倍数阈值']:.12f}")
        log(
            "改进mu_cmp认证下界=1对应传播率倍数："
            f"{thresholds['改进比较下界条件的传播率倍数阈值']:.12f}"
        )

        log("\n[阶段3/7] 七个代表性传播率情景")
        scenario_results = []
        for index, scenario in enumerate(SCENARIOS, start=1):
            log(f"情景进度：{index}/{len(SCENARIOS)}")
            result = run_scenario(scenario)
            scenario_results.append(result)

        log("\n[阶段4/7] 汇总根、区域认证和有限差分结果")
        summary_rows = [r["summary"] for r in scenario_results]
        comparison_rows = [
            row for r in scenario_results for row in r["comparison_rows"]
        ]
        dfe_rows = []
        full_domain_rows = []
        certificate_rows = []
        certificate_box_rows = []
        unresolved_box_rows = []
        fd_rows = []
        equilibrium_rows = []
        root_diagnostic_rows = []

        for result in scenario_results:
            dfe_row = dict(result["dfe"])
            dfe_row["情景"] = result["scenario"]
            dfe_row["传播率倍数"] = result["beta_multiplier"]
            dfe_rows.append(dfe_row)
            full_domain_rows.append(result["full_domain"])
            fd_rows.extend(result["fd_rows"])
            equilibrium_rows.extend(result["equilibria"])
            root_diagnostic_rows.extend(result["root_diagnostics"])
            certificate_box_rows.extend(result["certified_box_rows"])
            unresolved_box_rows.extend(result["unresolved_box_rows"])
            if result["certificate"] is not None:
                certificate_rows.append(result["certificate"])

        checks_rows, max_fd_error = build_verification_checks(
            scenario_results, fd_rows
        )
        passed_count = sum(row["是否通过"] for row in checks_rows)
        total_checks = len(checks_rows)

        log("\n[阶段5/7] 自动核验结果")
        for row in checks_rows:
            log(f"核验：{row['核验项目']}：{'通过' if row['是否通过'] else '未通过'}")
        log(f"自动核验通过：{passed_count}/{total_checks}")
        log(f"解析Jacobian与有限差分最大误差：{max_fd_error:.3e}")

        log("\n[阶段6/7] 写入 CSV、TXT、JSON 和论文图形")
        output_files = {
            "情景汇总": output_dir / f"{prefix}_scenario_summary.csv",
            "比较矩阵": output_dir / f"{prefix}_comparison_matrix.csv",
            "区域认证汇总": output_dir / f"{prefix}_regional_p_matrix_certificate.csv",
            "区域已认证子盒": output_dir / f"{prefix}_regional_certificate_boxes.csv",
            "区域未认证子盒": output_dir / f"{prefix}_regional_unresolved_boxes.csv",
            "DFE兼容性": output_dir / f"{prefix}_DFE_compatibility.csv",
            "全域有限样本诊断": output_dir / f"{prefix}_full_domain_sample_summary.csv",
            "Jacobian有限差分": output_dir / f"{prefix}_Jacobian_FD_validation.csv",
            "地方病平衡点": output_dir / f"{prefix}_endemic_equilibria.csv",
            "多初值求根诊断": output_dir / f"{prefix}_root_diagnostics.csv",
            "传播率阈值扫描": output_dir / f"{prefix}_beta_parameter_scan.csv",
            "自动核验": output_dir / f"{prefix}_verification_results.csv",
        }

        write_csv_chinese(output_files["情景汇总"], summary_rows)
        write_csv_chinese(output_files["比较矩阵"], comparison_rows)
        write_csv_chinese(output_files["区域认证汇总"], certificate_rows)
        write_csv_chinese(output_files["区域已认证子盒"], certificate_box_rows)
        write_csv_chinese(output_files["区域未认证子盒"], unresolved_box_rows)
        write_csv_chinese(output_files["DFE兼容性"], dfe_rows)
        write_csv_chinese(output_files["全域有限样本诊断"], full_domain_rows)
        write_csv_chinese(output_files["Jacobian有限差分"], fd_rows)
        write_csv_chinese(output_files["地方病平衡点"], equilibrium_rows)
        write_csv_chinese(output_files["多初值求根诊断"], root_diagnostic_rows)
        write_csv_chinese(output_files["传播率阈值扫描"], beta_rows)
        write_csv_chinese(output_files["自动核验"], checks_rows)

        figure_dir = output_dir / f"run_{timestamp}"
        figure_dir.mkdir(exist_ok=False)
        figure_paths = generate_figures(
            figure_dir, beta_rows, scenario_results, active_font
        )
        write_parameter_text(parameter_path, timestamp, active_font, thresholds)
        write_summary_text(
            summary_path, timestamp, scenario_results, checks_rows,
            thresholds, max_fd_error
        )
        write_json_record(
            json_path, timestamp, active_font, scenario_results,
            thresholds, checks_rows, beta_rows
        )

        log("\n[阶段7/7] 最终报告")
        for key, path in output_files.items():
            log(f"{key}：{path.name}")
        log(f"参数记录TXT：{parameter_path.name}")
        log(f"实验总结TXT：{summary_path.name}")
        log(f"完整结构化JSON：{json_path.name}")
        log(f"图形文件数量：{len(figure_paths)}")
        for path in figure_paths:
            log(f"图形：{path.name}")

        log("\n各情景核心结果：")
        for result in scenario_results:
            row = result["summary"]
            log(
                f"  {row['情景']}：c_beta={row['共同传播率倍数']:.3f}，"
                f"R0={row['基本再生数R0']:.6f}，"
                f"mu_lb={row['原比较谱半径下界mu_lb']:.6f}，"
                f"mu_cmp_cert={row['改进比较谱半径认证下界mu_cmp_cert']:.6f}，"
                f"正根数={row['检测到的正根数量']}，"
                f"分类={row['情景分类']}，"
                f"区域认证={row['区域认证状态']}"
            )
            if row["区域P矩阵严格认证通过"]:
                log(
                    f"    严格余量：J11>={row['区域J11严格下界']:.6e}，"
                    f"J22>={row['区域J22严格下界']:.6e}，"
                    f"det>={row['区域行列式严格下界']:.6e}"
                )

        log("\n数学解释：")
        log("1. A_cmp_num是认证上下界的中点近似，A_cmp_cert是精确A_cmp的严格逐元素下界。")
        log("2. R0>1 保证正地方病平衡点存在；mu_cmp_cert>1 用于比较定位，L<1 保证内层通勤解唯一。")
        log("3. 比较平衡点严格下界用于构造包含所有正地方病平衡点的Omega_safe。")
        log("4. 只有全部区间子盒通过，才认定区域P-matrix严格认证，从而得到唯一性结论。")
        log("5. 网格抽样和随机抽样仅作诊断，不能替代连续区域区间认证。")
        log("6. 若 mu_cmp_cert<=1，本比较下界不提供正的定位矩形。存在性按 R0 判定。")
        log("7. 本实验的P-matrix唯一性结论不等于地方病平衡点的六维局部渐近稳定性。")

        elapsed = time.time() - start_clock
        log(f"\n结束时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log(f"总耗时：{elapsed:.2f} 秒")
        log(f"全部结果保存位置：{output_dir}")
        log("=" * 88)

        if passed_count < total_checks:
            log("注意：部分自动核验未通过，请先检查对应 CSV 和日志，不要直接写入论文结论。")

    except Exception as exc:
        log("\n程序运行出现异常：")
        log(str(exc))
        log(traceback.format_exc())
        raise
    finally:
        plt.close("all")
        if LOG_HANDLE is not None:
            LOG_HANDLE.close()
            LOG_HANDLE = None


if __name__ == "__main__":
    main()
