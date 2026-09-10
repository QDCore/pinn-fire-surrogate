"""Figure 2 — ISO 834 PINN 학습 동역학 + 3-seed 안정성 + FEM 비교"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, os, json
from pathlib import Path

plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 10, "axes.unicode_minus": False})
os.makedirs("figures", exist_ok=True)

# 데이터 로드
ROOT_ABC = Path("../04_outputs/v3_fire_scenario/iso834_optionABC_ensemble")
SEEDS = [42, 123, 2024]
seed_logs = {s: pd.read_csv(ROOT_ABC / f"seed{s}" / "training_log.csv") for s in SEEDS}
abc_summary = json.load(open(ROOT_ABC / "final_summary.json"))
bm = json.load(open("../04_outputs/v3_fire_scenario/benchmark_fem_vs_pinn/benchmark.json"))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))

# (a) 3-seed 수렴 곡선 (Adam + LBFGS) — log scale
ax = axes[0]
colors = ['#1E88E5', '#43A047', '#E53935']
for s, c in zip(SEEDS, colors):
    df = seed_logs[s]
    ax.plot(df["epoch"], df["combined"]*100, label=f"seed {s}", color=c, linewidth=1.5, alpha=0.85)

# 앙상블 표시 (수평선)
ens_comb = abc_summary["ensemble_combined"] * 100
ax.axhline(ens_comb, color='black', linestyle='--', linewidth=2, label=f"Ensemble = {ens_comb:.4f}%")
ax.axvline(500, color="gray", linestyle=":", linewidth=1)
ax.text(498, 12, "Adam→LBFGS", rotation=90, ha="right", va="center", fontsize=8, color="gray")
ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("Validation combined NMAE (%)")
ax.set_title(f"(a) 3-seed 수렴 + 앙상블\n"
             f"단일 평균 0.0915 ± 0.0008%, 앙상블 {ens_comb:.4f}%",
             fontsize=10, fontweight="bold")
ax.legend(fontsize=8.5, loc="upper right")
ax.grid(True, alpha=0.3, which="both")

# (b) 누적 개선 막대그래프
ax = axes[1]
stages = ['v2\n(시작)', '옵션 A\n(LBFGS\n연장)', '옵션 A+B\n(BC 손실\n추가)', '옵션 A+B+C\n(앙상블)']
values = [0.2400, 0.0855, 0.0897, 0.0562]
colors_bar = ['#9E9E9E', '#FFB74D', '#FB8C00', '#E53935']
bars = ax.bar(stages, values, color=colors_bar, edgecolor='black', linewidth=1.2)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
            f"{v:.4f}%", ha='center', va='bottom', fontsize=9, fontweight='bold')
# 개선율 annotate
for i in range(1, len(values)):
    improvement = (values[0] - values[i]) / values[0] * 100
    ax.text(i, values[i]/2, f"-{improvement:.0f}%\nvs v2",
            ha='center', va='center', fontsize=9, color='white', fontweight='bold')
ax.set_ylabel("Validation combined NMAE (%)")
ax.set_title(f"(b) 누적 개선: v2 → 앙상블 (-77%)\n"
             f"단계별 효과 정량 비교", fontsize=10, fontweight="bold")
ax.grid(True, alpha=0.3, axis='y')
ax.set_ylim(0, 0.30)

# (c) FEM vs PINN 추론 속도
ax = axes[2]
inf = bm["pinn_inference_time_ms"]
Ns = [r["N"] for r in inf]
times_pinn = [r["time_ms"] for r in inf]
fem_time_ms = bm["fem_solve_time_s"]["mean"] * 1000
ax.bar([str(n) for n in Ns], times_pinn, color="#1E88E5", alpha=0.85, label="PINN forward")
ax.axhline(fem_time_ms, color="#E53935", linewidth=2.2, linestyle="--",
           label=f"FDM 풀이 ({fem_time_ms:.0f} ms, N 무관)")
for i, (n, t) in enumerate(zip(Ns, times_pinn)):
    if t < fem_time_ms:
        ax.text(i, t * 1.15, f"{t:.1f} ms\n({fem_time_ms/t:.0f}× faster)",
                ha="center", va="bottom", fontsize=8.5)
    else:
        ax.text(i, t * 1.05, f"{t:.0f} ms", ha="center", va="bottom", fontsize=8.5)
ax.set_yscale("log"); ax.set_xlabel("Query 점 수 N"); ax.set_ylabel("추론 시간 (ms, log)")
ax.set_title(f"(c) FDM vs PINN 추론 속도\n"
             f"N=1,000: {times_pinn[1]:.1f} ms ({fem_time_ms/times_pinn[1]:.0f}배)",
             fontsize=10, fontweight="bold")
ax.legend(fontsize=8.5, loc="upper left")
ax.grid(True, alpha=0.3, which="both", axis="y")

plt.suptitle("Figure 2. ISO 834 화재 노출 정육면체 — 3-seed 앙상블 학습 동역학 + FDM 대비 추론 속도",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("figures/fig2_convergence_stability.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved figures/fig2_convergence_stability.png")
print(f"앙상블 최종: comb={ens_comb:.4f}%")
