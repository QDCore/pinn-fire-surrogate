"""발표 자료용 그림 생성 스크립트
출력 그림 (8개):
  fig01_iso834_curve.png         - ISO 834 화재 곡선
  fig02_architecture.png          - 4D PINN 아키텍처 도식
  fig03_training_curves.png       - 학습 곡선 (실제 학습 로그 기반)
  fig04_rar_sampling.png          - RAR 중요도 샘플링 시각화
  fig05_dynamic_weighting.png     - 동적 손실 가중치 스케줄
  fig06_results_bar.png           - 최종 결과 비교 (Bar chart)
  fig07_fem_fdm_pinn_compare.png  - FEM/FDM/PINN 비교
  fig08_data_snapshots.png        - 데이터 스냅샷 시점 분포
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

# 한글 폰트 설정 (Windows)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.default'] = 'regular'
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['savefig.bbox'] = 'tight'

# Helper: minus 기호를 ASCII로 강제
import matplotlib.ticker as mticker
def _fix_log_yticks(ax):
    """log scale y축의 minus 기호를 ASCII hyphen으로 변경"""
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda y, _: f"$10^{{{int(np.log10(y))}}}$" if y > 0 else "0"))

OUT = r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\PPT_발표자료"
os.makedirs(OUT, exist_ok=True)

# 색상 팔레트
NAVY = "#1F3A5F"
ORANGE = "#E07B00"
GRAY = "#555555"
LIGHT_GRAY = "#CCCCCC"
GREEN = "#2E8B57"
RED = "#C0392B"
BLUE = "#3498DB"

# =============================================================================
# Figure 1 — ISO 834 화재 곡선
# =============================================================================
def fig01_iso834():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    t_sec = np.linspace(0, 600, 600)
    t_min = t_sec / 60.0
    T_iso = 345.0 * np.log10(8.0 * t_min + 1.0) + 20.0

    ax.plot(t_sec, T_iso, color=NAVY, linewidth=3, label="ISO 834 표준 화재 곡선")
    ax.fill_between(t_sec, 20, T_iso, alpha=0.15, color=ORANGE)

    snap_t = [1, 5, 15, 30, 60, 120, 300, 600]
    snap_T = [345.0 * np.log10(8.0 * (t / 60.0) + 1.0) + 20.0 for t in snap_t]
    ax.scatter(snap_t, snap_T, s=80, color=ORANGE, zorder=5,
               edgecolor=NAVY, linewidth=1.5, label="데이터 스냅샷 (8개)")
    for t, T in zip(snap_t, snap_T):
        ax.annotate(f"{int(T)}°C", xy=(t, T), xytext=(5, -15),
                    textcoords="offset points", fontsize=9, color=GRAY)

    ax.set_xlabel("시간 t [초]", fontsize=13)
    ax.set_ylabel("표면 온도 T [°C]", fontsize=13)
    ax.set_title("ISO 834 표준 화재 곡선\n$T_{face}(t) = 345 \\log_{10}(8 t_{min} + 1) + 20$",
                 fontsize=14, color=NAVY)
    ax.set_xlim(-5, 605)
    ax.set_ylim(0, 800)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc="lower right")
    plt.savefig(os.path.join(OUT, "fig01_iso834_curve.png"))
    plt.close()
    print("  saved fig01_iso834_curve.png")


# =============================================================================
# Figure 2 — 4D PINN 아키텍처 도식
# =============================================================================
def fig02_architecture():
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    def box(x, y, w, h, text, color, text_color="white", fontsize=11):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                              linewidth=2, edgecolor=NAVY, facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight='bold')

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=2, color=NAVY))

    # 입력
    box(0.3, 3.3, 1.6, 1.4, "입력\n(x, y, z, t)", LIGHT_GRAY, NAVY, 12)
    arrow(1.95, 4.0, 2.7, 4.0)

    # Fourier Encoding
    box(2.7, 3.0, 2.2, 2.0,
        "Fourier\nEncoding\n공간 L=4\n시간 L=2", BLUE, "white", 11)
    arrow(4.95, 4.0, 5.6, 4.0)

    # Trunk
    box(5.6, 2.8, 2.4, 2.4,
        "공유 Trunk MLP\n5-layer\nhidden=128\nTanh", NAVY, "white", 11)
    arrow(8.05, 4.5, 9.1, 6.0)
    arrow(8.05, 3.5, 9.1, 2.0)

    # Temp Branch
    box(9.1, 5.2, 2.4, 1.8,
        "Temp Branch\n4-layer (h=512)", ORANGE, "white", 11)
    arrow(11.55, 6.1, 12.3, 6.1)

    # Disp Branch
    box(9.1, 1.0, 2.4, 1.8,
        "Disp Branch\n3-layer (h=256)", GREEN, "white", 11)
    arrow(11.55, 1.9, 12.3, 1.9)

    # 출력
    box(12.3, 5.5, 1.5, 1.2, "T\n(온도)", LIGHT_GRAY, NAVY, 12)
    box(12.3, 1.3, 1.5, 1.2, "(u, v, w)\n(변위)", LIGHT_GRAY, NAVY, 12)

    # 타이틀 / 사양
    ax.text(7, 7.6, "Fourier 인코딩 기반 분리 브랜치 4D PINN",
            ha="center", fontsize=15, color=NAVY, fontweight='bold')
    ax.text(7, 7.2, "총 파라미터: 약 1.09M  |  활성화 함수: Tanh",
            ha="center", fontsize=11, color=GRAY, style='italic')

    plt.savefig(os.path.join(OUT, "fig02_architecture.png"))
    plt.close()
    print("  saved fig02_architecture.png")


# =============================================================================
# Figure 3 — 학습 곡선 (실제 학습 로그 기반)
# =============================================================================
def fig03_training_curves():
    base = (r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs"
            r"\v3_fire_scenario\iso834_optionABC_ensemble")
    seeds = [42, 123, 2024]
    seed_colors = {42: NAVY, 123: BLUE, 2024: GREEN}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for seed in seeds:
        df = pd.read_csv(os.path.join(base, f"seed{seed}", "training_log.csv"))
        df['T_pct'] = df['T_nmae'] * 100
        df['u_pct'] = df['uvw_nmae'] * 100

        axes[0].plot(df['epoch'], df['T_pct'], color=seed_colors[seed],
                     linewidth=2, label=f"Seed {seed}", alpha=0.8)
        axes[1].plot(df['epoch'], df['u_pct'], color=seed_colors[seed],
                     linewidth=2, label=f"Seed {seed}", alpha=0.8)

    for ax, title, ylabel in [(axes[0], "온도 NMAE 학습 곡선", "T NMAE [%]"),
                               (axes[1], "변위 NMAE 학습 곡선", "u NMAE [%]")]:
        ax.axvline(500, color=RED, linestyle='--', linewidth=1.5, alpha=0.7)
        ax.text(500, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1,
                "Adam → L-BFGS", color=RED, ha='left', va='top',
                fontsize=10, fontweight='bold')
        ax.set_yscale('log')
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=13, color=NAVY)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=10, loc='upper right')
        _fix_log_yticks(ax)

    fig.suptitle("Adam → L-BFGS 2단계 학습 — 3 Seed 학습 곡선",
                 fontsize=14, color=NAVY, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig03_training_curves.png"))
    plt.close()
    print("  saved fig03_training_curves.png")


# =============================================================================
# Figure 4 — RAR 샘플링 시각화
# =============================================================================
def fig04_rar_sampling():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    np.random.seed(0)

    # 무작위 샘플링 — 균일 분포
    n = 200
    x = np.random.uniform(0, 1, n)
    y = np.random.uniform(0, 1, n)
    axes[0].scatter(x, y, s=25, color=NAVY, alpha=0.6, edgecolor='none')
    axes[0].set_title("(a) 무작위 샘플링\n(잔차 큰 영역 충분히 샘플링 못함)",
                      fontsize=12, color=NAVY)

    # RAR 샘플링 — 표면(가장자리)에 집중
    n_inside = 60
    n_surface = 140
    x1 = np.random.uniform(0, 1, n_inside)
    y1 = np.random.uniform(0, 1, n_inside)
    # 표면 근처 (boundary)
    surface_pts = []
    while len(surface_pts) < n_surface:
        xx = np.random.uniform(0, 1)
        yy = np.random.uniform(0, 1)
        d = min(xx, 1 - xx, yy, 1 - yy)
        if d < 0.15 and np.random.uniform() < 1 - d / 0.15:
            surface_pts.append((xx, yy))
    surface_pts = np.array(surface_pts)
    axes[1].scatter(x1, y1, s=25, color=NAVY, alpha=0.4, edgecolor='none',
                    label='기본 collocation')
    axes[1].scatter(surface_pts[:, 0], surface_pts[:, 1], s=35, color=ORANGE,
                    alpha=0.8, edgecolor=NAVY, linewidth=0.5,
                    label='RAR 추가점 (잔차 큰 영역)')
    axes[1].set_title("(b) RAR 중요도 샘플링\n(50 epoch마다 잔차 상위 점 추가)",
                      fontsize=12, color=NAVY)
    axes[1].legend(loc='upper center', fontsize=10)

    for ax in axes:
        # 화재 표면 (경계) 강조
        for spine_pos in ['top', 'bottom', 'left', 'right']:
            ax.spines[spine_pos].set_color(RED)
            ax.spines[spine_pos].set_linewidth(3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')

    fig.suptitle("Residual Adaptive Refinement (RAR) — 화재 표면(빨간 경계) 근처에 잔차 집중",
                 fontsize=13, color=NAVY, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig04_rar_sampling.png"))
    plt.close()
    print("  saved fig04_rar_sampling.png")


# =============================================================================
# Figure 5 — 동적 손실 가중치 스케줄
# =============================================================================
def fig05_dynamic_weighting():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    epochs = np.arange(0, 500)
    W_HEAT, W_EQ, W_IC, W_BC = 1e-4, 1e-4, 1e-2, 1e-2
    WARMUP = 100

    factor = np.minimum(1.0, epochs / max(1, WARMUP))
    w_heat = W_HEAT * factor
    w_ic = W_IC * factor

    # 데이터 손실은 항상 1.0
    ax.axhline(1.0, color=NAVY, linewidth=2.5, label="W_data = 1.0 (항상 활성)")
    ax.plot(epochs, w_ic, color=ORANGE, linewidth=2.5, label="w_IC, w_BC = 1e-2 x scale")
    ax.plot(epochs, w_heat, color=GREEN, linewidth=2.5, label="w_heat, w_eq = 1e-4 x scale")

    # warmup 영역
    ax.axvspan(0, 100, alpha=0.15, color=ORANGE)
    ax.text(50, 0.5, "Warmup\n(0~100 epoch)\n물리 손실 점진 활성화",
            ha='center', va='center', fontsize=11,
            color=ORANGE, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.4", fc='white', ec=ORANGE, lw=1.5))
    ax.axvline(100, color=RED, linestyle='--', linewidth=1.5, alpha=0.7)

    ax.set_yscale('log')
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("손실 가중치 (log scale)", fontsize=13)
    ax.set_title("Dynamic Loss Weighting — Warmup Scheduling",
                 fontsize=14, color=NAVY)
    ax.set_xlim(0, 500)
    ax.set_ylim(1e-6, 5)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=11, loc='lower right')
    _fix_log_yticks(ax)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig05_dynamic_weighting.png"))
    plt.close()
    print("  saved fig05_dynamic_weighting.png")


# =============================================================================
# Figure 6 — 최종 결과 비교 (Bar chart)
# =============================================================================
def fig06_results_bar():
    base = (r"C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs"
            r"\v3_fire_scenario\iso834_optionABC_ensemble")
    with open(os.path.join(base, "final_summary.json"), 'r') as f:
        summary = json.load(f)

    seeds = [s['seed'] for s in summary['individual_seeds']]
    T_vals = [s['T_nmae'] * 100 for s in summary['individual_seeds']] + \
             [summary['ensemble_T_nmae'] * 100]
    u_vals = [s['uvw_nmae'] * 100 for s in summary['individual_seeds']] + \
             [summary['ensemble_uvw_nmae'] * 100]
    c_vals = [s['combined'] * 100 for s in summary['individual_seeds']] + \
             [summary['ensemble_combined'] * 100]
    labels = [f"Seed {s}" for s in seeds] + ["Ensemble\n(Ours)"]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(labels))
    w = 0.27

    colors_ens = [NAVY, BLUE, GREEN, ORANGE]
    bar_T = ax.bar(x - w, T_vals, w, label="T NMAE", color=NAVY, alpha=0.85)
    bar_u = ax.bar(x, u_vals, w, label="u NMAE", color=GREEN, alpha=0.85)
    bar_c = ax.bar(x + w, c_vals, w, label="Combined NMAE", color=ORANGE, alpha=0.85)

    # 값 표기
    for bars in [bar_T, bar_u, bar_c]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.003,
                    f"{h:.3f}", ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("NMAE [%]", fontsize=13)
    ax.set_title("단일 시드 vs 3-seed 앙상블 검증 NMAE 비교\n"
                 "Combined NMAE: 0.0915% → 0.056% (약 39% 향상)",
                 fontsize=13, color=NAVY)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, max(T_vals + u_vals + c_vals) * 1.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig06_results_bar.png"))
    plt.close()
    print("  saved fig06_results_bar.png")


# =============================================================================
# Figure 7 — FEM/FDM/PINN 비교
# =============================================================================
def fig07_fem_fdm_pinn_compare():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    np.random.seed(1)

    # FEM — 불규칙 메시 (삼각형 격자 모사)
    ax = axes[0]
    pts = np.random.rand(40, 2)
    pts = np.vstack([pts, np.array([[0, 0], [1, 0], [1, 1], [0, 1],
                                     [0.5, 0], [0.5, 1], [0, 0.5], [1, 0.5]])])
    from scipy.spatial import Delaunay
    tri = Delaunay(pts)
    ax.triplot(pts[:, 0], pts[:, 1], tri.simplices, color=NAVY, lw=0.8)
    ax.scatter(pts[:, 0], pts[:, 1], s=18, color=NAVY)
    ax.set_title("(a) FEM\n불규칙 메시 (자유 형상)", fontsize=12, color=NAVY)

    # FDM — 규칙 격자
    ax = axes[1]
    n = 12
    xs = np.linspace(0, 1, n)
    for v in xs:
        ax.axvline(v, color=NAVY, lw=0.8)
        ax.axhline(v, color=NAVY, lw=0.8)
    X, Y = np.meshgrid(xs, xs)
    ax.scatter(X.ravel(), Y.ravel(), s=18, color=NAVY)
    ax.set_title("(b) FDM\n규칙 격자 (정형 형상)", fontsize=12, color=NAVY)

    # PINN — 무작위 collocation 점 (mesh-free)
    ax = axes[2]
    n = 200
    xs = np.random.rand(n)
    ys = np.random.rand(n)
    ax.scatter(xs, ys, s=18, color=ORANGE, alpha=0.7)
    ax.set_title("(c) PINN (본 연구)\n격자 없음 (Mesh-free)",
                 fontsize=12, color=ORANGE, fontweight='bold')

    for ax in axes:
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine_pos in ['top', 'bottom', 'left', 'right']:
            ax.spines[spine_pos].set_color(GRAY)
            ax.spines[spine_pos].set_linewidth(1.5)

    fig.suptitle("FEM vs FDM vs PINN — 도메인 표현 방식의 차이",
                 fontsize=14, color=NAVY, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig07_fem_fdm_pinn_compare.png"))
    plt.close()
    print("  saved fig07_fem_fdm_pinn_compare.png")


# =============================================================================
# Figure 8 — 데이터 스냅샷 시점 분포
# =============================================================================
def fig08_data_snapshots():
    fig, ax = plt.subplots(figsize=(16, 7.5))
    snap_t = [1, 5, 15, 30, 60, 120, 300, 600]
    n_per = 1500
    total = len(snap_t) * n_per

    for i, t in enumerate(snap_t):
        ax.bar(t, n_per, width=t * 0.5, color=ORANGE, edgecolor=NAVY,
               linewidth=2.5, alpha=0.9)
        ax.text(t, n_per + 70, f"{t}s\n({n_per})", ha='center', va='bottom',
                fontsize=19, color=NAVY, fontweight='bold')

    ax.set_xscale('log')
    ax.set_xlabel("시간 t [초] (log scale)", fontsize=21)
    ax.set_ylabel("샘플 수", fontsize=21)
    ax.set_title(f"데이터 스냅샷 시점 (Log-spaced) — 총 {total:,}점\n"
                 f"초기 transient를 잘 캡처하기 위해 앞쪽을 촘촘히 배치",
                 fontsize=20, color=NAVY)
    ax.set_xlim(0.5, 1000)
    ax.set_ylim(0, 2100)
    ax.tick_params(axis='both', labelsize=17)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig08_data_snapshots.png"), dpi=300)
    plt.close()
    print("  saved fig08_data_snapshots.png")


# =============================================================================
# Run all
# =============================================================================
if __name__ == "__main__":
    print(f"출력 폴더: {OUT}\n")
    fig01_iso834()
    fig02_architecture()
    fig03_training_curves()
    fig04_rar_sampling()
    fig05_dynamic_weighting()
    fig06_results_bar()
    try:
        fig07_fem_fdm_pinn_compare()
    except ImportError:
        print("  [skip] fig07: scipy.spatial 필요")
    fig08_data_snapshots()
    print("\n완료. 폴더 확인:", OUT)
