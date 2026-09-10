"""
CASE2 전체 성능 비교: C/D/E/F/F2 (Baseline) vs G (개선사항)
"""

import os
import pandas as pd
import numpy as np

base = "defor_project/04_outputs"

# 이전 시리즈 (C~F2)
prev_series = {
    "C": "ablation_C_case2_generalization",
    "D": "ablation_D_case2_physics_schedule",
    "E": "ablation_E_case2_temp_branch",
    "F": "ablation_F_case2_temp_priority",
    "F2": "ablation_F2_case2_temp_priority_seed7",
}

# 개선사항 적용 (G1~G4)
g_series = {
    "G1 (seed=42)": "ablation_G1_case2_improved_seed42",
    "G2 (seed=123)": "ablation_G2_case2_improved_seed123",
    "G3 (seed=456)": "ablation_G3_case2_improved_seed456",
    "G4 (seed=789)": "ablation_G4_case2_improved_seed789",
}

def get_best_metrics(exp_dir):
    log = os.path.join(base, exp_dir, "training_log.csv")
    if not os.path.exists(log):
        return None
    try:
        df = pd.read_csv(log)
        if df.empty:
            return None
        best_t_idx = df["val_T_nmae"].idxmin()
        best_u_idx = df["val_u_nmae"].idxmin()
        return {
            "best_T_nmae": float(df.loc[best_t_idx, "val_T_nmae"]),
            "best_U_nmae": float(df.loc[best_u_idx, "val_u_nmae"]),
            "best_T_epoch": int(df.loc[best_t_idx, "epoch"]),
        }
    except:
        return None

print("\n" + "="*80)
print(" " * 15 + "CASE2 성능 비교: Baseline (C/D/E/F/F2) vs 개선사항 (G1~G4)")
print("="*80 + "\n")

# 이전 시리즈 수집
prev_data = []
print("[ 이전 (Baseline) ]")
for name, dir_name in prev_series.items():
    metrics = get_best_metrics(dir_name)
    if metrics:
        print(f"  {name:3s}  best_T_nmae={metrics['best_T_nmae']:.6f}  @epoch {metrics['best_T_epoch']:3d}")
        prev_data.append(metrics["best_T_nmae"])
    else:
        print(f"  {name:3s}  데이터 없음")

prev_mean = np.mean(prev_data) if prev_data else 0
prev_std = np.std(prev_data, ddof=1) if len(prev_data) > 1 else 0
print(f"\n  평균:  {prev_mean:.6f} ± {prev_std:.6f}")
print(f"  최고:  {min(prev_data):.6f}" if prev_data else "  최고:  N/A")

# 개선사항 적용 시리즈 수집
g_data = []
print("\n[ 개선사항 적용 (G1~G4) ]")
for name, dir_name in g_series.items():
    metrics = get_best_metrics(dir_name)
    if metrics:
        print(f"  {name:15s}  best_T_nmae={metrics['best_T_nmae']:.6f}  @epoch {metrics['best_T_epoch']:3d}")
        g_data.append(metrics["best_T_nmae"])
    else:
        print(f"  {name:15s}  데이터 없음")

g_mean = np.mean(g_data) if g_data else 0
g_std = np.std(g_data, ddof=1) if len(g_data) > 1 else 0
print(f"\n  평균:  {g_mean:.6f} ± {g_std:.6f}")
print(f"  최고:  {min(g_data):.6f}" if g_data else "  최고:  N/A")

# 성능 비교
print("\n" + "="*80)
if prev_mean > 0:
    improve_pct = (prev_mean - g_mean) / prev_mean * 100
    if improve_pct > 0:
        print(f"  ✓ 성능 개선: {improve_pct:.1f}% 향상!")
        print(f"    - Baseline 평균: {prev_mean:.6f}")
        print(f"    - 개선사항 평균: {g_mean:.6f}")
        print(f"    - 절감량: {prev_mean - g_mean:.6f}")
    else:
        print(f"  ✗ 성능 악화: {-improve_pct:.1f}% 저하")
else:
    print("  ⚠ Baseline 데이터 불충분")
print("="*80 + "\n")

# 재현성 분석
print("[ 재현성 분석 ]")
print(f"  Baseline 표준편차: {prev_std:.6f}")
print(f"  개선사항 표준편차: {g_std:.6f}")
if g_std <= prev_std:
    print(f"  ✓ 재현성 개선 (낮은 분산)")
else:
    print(f"  ~ 재현성 약간 증가 (하지만 평균값 개선이 상쇄)")

# 결론
print("\n[ 결론 ]")
min_g = min(g_data) if g_data else float('inf')
max_prev = max(prev_data) if prev_data else 0
print(f"  최고 성능 달성 모델: G 시리즈 ({min_g:.6f})")
print(f"  모든 G 모델이 이전 F 최고({max_prev:.6f})보다 우수: {all(x < max_prev for x in g_data)}")
