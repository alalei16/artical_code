"""绘制双斑块 SIS 模型机制图，导出 PDF、EPS 和高清 PNG。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath


# 输出到脚本所在目录。修改 PNG_DPI 可调整 PNG 的分辨率。
OUTPUT_DIR = Path(__file__).resolve().parent
FIGURE_NAME = "two_patch_sis_model_mechanism"
PNG_DPI = 600


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(180/25.4, 117/25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 180), ylim=(0, 117))
    ax.set_axis_off()
    ink, gray = "#18273a", "#536175"
    blue, teal, orange = "#255486", "#1b685b", "#954c26"
    blue_bg, teal_bg, orange_bg = "#eff5fb", "#eff8f5", "#fcf2e9"

    def text(x, y, s, *, size=9, color=ink, ha="center", bold=False, bg=None):
        bbox = dict(facecolor=bg, edgecolor="none", pad=0.6) if bg else None
        return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center",
                       weight="semibold" if bold else "normal", bbox=bbox, zorder=5)

    def box(x, y, w, h, title, formula, *, edge=blue, face=blue_bg, formula_size=11):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.25",
                                   linewidth=.8,edgecolor=edge,facecolor=face,zorder=2))
        text(x+w/2,y+h*.72,title,size=8.3,color=edge,bold=True)
        text(x+w/2,y+h*.30,formula,size=formula_size)

    def route(points, color=gray, width=1.0, dash=False):
        # 箭头表示模型依赖，跨斑块连线按居民来源着色。
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO]*(len(points)-1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=9,
                                     linewidth=width,color=color,linestyle="--" if dash else "-",
                                     capstyle="round",joinstyle="round",zorder=3))

    text(5,111,"(a)  Residence-time mixing",ha="left",size=11,bold=True)
    text(32,103,"Home population",size=8.4,color=gray,bold=True)
    text(148,103,"Geographical location",size=8.4,color=gray,bold=True)
    for i, y, tone, pale in [(1,83,blue,blue_bg),(2,61,teal,teal_bg)]:
        box(5,y,54,16,f"Patch {i} residents",rf"$S_{i}+I_{i}=N_{i},\quad x_{i}=I_{i}/N_{i}$",edge=tone,face=pale)
        box(121,y,54,16,f"Patch {i} as a location",rf"$D_{i},\quad \overline{{x}}_{i},\quad \beta_{i}\overline{{x}}_{i}$",edge=tone,face=pale)
    for start,end,label,lx,ly,color in [
        (93,93,r"$\pi_{11}$",90,96,blue),(67,67,r"$\pi_{22}$",90,64,teal),
        (86,74,r"$\pi_{12}$",108,80.0,blue),(74,86,r"$\pi_{21}$",108,87.6,teal),
    ]:
        route([(59.3,start),(120.5,end)],color)
        text(lx,ly,label,size=10,color=color,bg="white")

    text(90,53,r"$\pi_{ii}=1-\pi_{ij}\;(j\ne i),\qquad D_j=\sum_k\pi_{kj}N_k,\qquad "
                 r"\overline{x}_j=\frac{\sum_k\pi_{kj}N_kx_k}{D_j},\qquad "
                 r"\lambda_i=\sum_j\pi_{ij}\beta_j\overline{x}_j$",size=12)
    ax.plot([5,175],[45,45],linewidth=.7,color="#cbd5df")
    text(5,40.5,"(b)  Risk and fatigue feedback",ha="left",size=11,bold=True)
    text(175,40.5,r"Representative route $i\to j$, $j\ne i$",ha="right",size=8.4,color=gray)

    box(5,17,37,12.5,"Perceived risk",r"$\dot P_k=\sigma_k(\overline{x}_k-P_k)$",formula_size=10.4)
    box(49,17,41,12.5,"Route suppression",r"$r_{ij}=\eta_i(1-F_i)\Theta_{ij}$",formula_size=10.5)
    box(97,17,34,12.5,"Commuting",r"$\pi_{ij}=q_i(1-r_{ij})$",formula_size=10.5)
    box(138,17,37,12.5,"Transmission and SIS",r"$\dot x_i=(1-x_i)\lambda_i-\gamma_ix_i$",edge=teal,face=teal_bg,formula_size=9.9)
    for x0,x1 in [(42.2,48.8),(90.2,96.8),(131.2,137.8)]:
        route([(x0,23.3),(x1,23.3)])
    route([(156.5,29.7),(156.5,34.2),(23.5,34.2),(23.5,29.7)],teal)
    text(90,34.2,r"Updated local prevalence $\overline{x}_k$",size=8.2,color=teal,bg="white")

    box(49,2,41,9.8,"Resident fatigue",r"$\dot F_i=\alpha_ir_{ij}-\delta_i F_i$",edge=orange,face=orange_bg,formula_size=10.5)
    route([(60.5,16.8),(60.5,12)],orange)
    route([(78.5,12),(78.5,16.8)],orange)
    text(58.7,14.3,"Builds fatigue",ha="right",size=7.5,color=orange)
    text(80.2,14.3,"Weakens suppression",ha="left",size=7.5,color=orange)
    text(175,8.3,r"$\Theta_{ij}=\omega\phi(P_i)+(1-\omega)\phi(P_j)$",ha="right",size=10)
    text(175,3.8,r"$\phi(P)=P/(K_P+P)$",ha="right",size=10)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "eps", "png"):
        path = OUTPUT_DIR / f"{FIGURE_NAME}.{extension}"
        # PDF 和 EPS 保持矢量；DPI 仅控制 PNG 像素密度。
        options = {"dpi": PNG_DPI} if extension == "png" else {}
        fig.savefig(path, format=extension, facecolor="white", **options)
        print(f"已生成：{path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
