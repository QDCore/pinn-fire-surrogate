"""
온도/변위 학습 병목 분석
- 이전 (C/D/E/F/F2) vs 개선사항 (G1~G4) 비교
- val_T_nmae / val_u_nmae 비율로 병목 정도 진단
"""

import os
import pandas as pd
import numpy as np

base = "defor_project/04_outputs"

prev_series = {
    "C": "ablation_C_case2_generalization",
    "D": "ablation_D_case2_physics_schedule",
    "E": "ablation_E_case2_temp_branch",
    "F": "ablation_F_case2_temp_priority",
    "F2": "ablation_F2_case2_temp_priority_seed7",
}

g_series = {
    "G1": "ablation_G1_case2_improved_seed42",
    "G2": "ablation_G2_case2_improved_seed123",
    "G3": "ablation_G3_case2_improved_seed456",
    "G4": "ablation_G4_case2_improved_seed789",
}

def analyze_balance(exp_dir):
    """온도/변위 학습 균형 분석"""
    log = os.path.join(base, exp_dir, "training_log.csv")
    if not os.path.exists(log):
        return None
    
    try:
        df = pd.read_csv(log)
        if df.empty:
            return None
        
        # 최고 성능 시점
        best_t_idx = df["val_T_nmae"].idxmin()
        best_u_idx = df["val_u_nmae"].idxmin()
        final_idx = len(df) - 1
        
        return {
            "final_T_nmae": float(df.loc[final_idx, "val_T_nmae"]),
            "final_u_nmae": float(df.loc[final_idx, "val_u_nmae"]),
            "best_T_nmae": float(df.loc[best_t_idx, "val_T_nmae"]),
            "best_u_nmae": float(df.loc[best_u_idx, "val_u_nmae"]),
            "best_T_epoch": int(df.loc[best_t_idx, "epoch"]),
            "best_u_epoch": int(df.loc[best_u_idx, "epoch"]),
        }
    except Exception as e:
        print(f"Error processing {exp_dir}: {e}")
        return None

print("\n" + "="*100)
print(" "*20 + "온도/변위 학습 병목 분석")
print("="*100 + "\n")

print("[ 이전 (C/D/E/F/F2) - 기본 설정 ]")
print("-" * 100)
print(f"{'Exp':3s} {'최종_T':>10s} {'최종_U':>10s} {'T/U_비율':>10s} {'최고_T':>10s} {'최고_U':>10s} {'T도달':>6s} {'U도달':>6s} {'평가':<15s}")
print("-" * 100)

prev_final_ratios = []
prev_best_ratios = []

for name, dir_name in prev_series.items():
    metrics = analyze_balance(dir_name)
    if metrics:
        final_ratio = metrics["final_T_nmae"] / max(metrics["final_u_nmae"], 1e-6)
        best_ratio = metrics["best_T_nmae"] / max(metrics["best_u_nmae"], 1e-6)
        prev_final_ratios.append(final_ratio)
        prev_best_ratios.append(best_ratio)
        
        # 평가
        if final_ratio > 2.0:
            eval = "병목 심각"
        elif final_ratio > 1.5:
            eval = "온도 지연"
        elif final_ratio > 1.0:
            eval = "약간 불균형"
        else:
            eval = "균형 양호"
        
        print(f"{name:3s} {metrics['final_T_nmae']:10.6f} {metrics['final_u_nmae']:10.6f} "
              f"{final_ratio:10.2f}x {metrics['best_T_nmae']:10.6f} {metrics['best_u_nmae']:10.6f} "
              f"{metrics['best_T_epoch']:6d} {metrics['best_u_epoch']:6d} {eval:<15s}")
    else:
        print(f"{name:3s} {'데이터 없음':<50s}")

prev_avg_final = np.mean(prev_final_ratios) if prev_final_ratios else 0
prev_avg_best = np.mean(prev_best_ratios) if prev_best_ratios else 0

print(f"{'평균':3s} {'':<10s} {'':<10s} {prev_avg_final:10.2f}x {'':<10s} {'':<10s}")
print("")

print("[ 개선사항 (G1~G4) - 온도 우선 + 경계 oversampling ]")
print("-" * 100)
print(f"{'Exp':3s} {'최종_T':>10s} {'최종_U':>10s} {'T/U_비율':>10s} {'최고_T':>10s} {'최고_U':>10s} {'T도달':>6s} {'U도달':>6s} {'평가':<15s}")
print("-" * 100)

g_final_ratios = []
g_best_ratios = []

for name, dir_name in g_series.items():
    metrics = analyze_balance(dir_name)
    if metrics:
        final_ratio = metrics["final_T_nmae"] / max(metrics["final_u_nmae"], 1e-6)
        best_ratio = metrics["best_T_nmae"] / max(metrics["best_u_nmae"], 1e-6)
        g_final_ratios.append(final_ratio)
        g_best_ratios.append(best_ratio)
        
        # 평가
        if final_ratio > 2.0:
            eval = "병목 심각"
        elif final_ratio > 1.5:
            eval = "온도 지연"
        elif final_ratio > 1.0:
            eval = "약간 불균형"
        else:
            eval = "균형 양호"
        
        print(f"{name:3s} {metrics['final_T_nmae']:10.6f} {metrics['final_u_nmae']:10.6f} "
              f"{final_ratio:10.2f}x {metrics['best_T_nmae']:10.6f} {metrics['best_u_nmae']:10.6f} "
              f"{metrics['best_T_epoch']:6d} {metrics['best_u_epoch']:6d} {eval:<15s}")
    else:
        print(f"{name:3s} {'데이터 없음':<50s}")

g_avg_final = np.mean(g_final_ratios) if g_final_ratios else 0
g_avg_best = np.mean(g_best_ratios) if g_best_ratios else 0

print(f"{'평균':3s} {'':<10s} {'':<10s} {g_avg_final:10.2f}x {'':<10s} {'':<10s}")
print("\n" + "="*100)

print("\n[ 진단 결과 ]")
print("-" * 100)

print(f"\n1. 최종 Epoch 기준 (Final)")
print(f"   이전 평균 T/U 비율: {prev_avg_final:.2f}x")
print(f"   개선사항 평균 T/U 비율: {g_avg_final:.2f}x")

if g_avg_final < prev_avg_final:
    improvement = (prev_avg_final - g_avg_final) / prev_avg_final * 100
    print(f"   ✓ 병목 완화: {improvement:.1f}% 개선 (비율 감소 = 온도/변위 균형 개선)")
else:
    print(f"   ⚠ 병목 악화: {(g_avg_final/prev_avg_final - 1)*100:.1f}% 증가")

print(f"\n2. 최고 성능 기준 (Best)")
print(f"   이전 평균 T/U 비율: {prev_avg_best:.2f}x")
print(f"   개선사항 평균 T/U 비율: {g_avg_best:.2f}x")

if g_avg_best < prev_avg_best:
    improvement = (prev_avg_best - g_avg_best) / prev_avg_best * 100
    print(f"   ✓ 병목 완화: {improvement:.1f}% 개선 (비율 감소 = 온도/변위 균형 개선)")
else:
    print(f"   ⚠ 병목 악화: {(g_avg_best/prev_avg_best - 1)*100:.1f}% 증가")

print(f"\n3. 정성평가")
print(f"   이전 상태:")
print(f"   - 온도 오차가 변위 오차의 약 {prev_avg_final:.1f}배 → 온도 수렴 지연 현상 존재")
print(f"   개선 후 상태:")
print(f"   - 온도 오차가 변위 오차의 약 {g_avg_final:.1f}배 → 균형 개선 {'✓' if g_avg_final < prev_avg_final else '?'}")

if g_avg_final < 1.5:
    print(f"   ✓ 온도/변위 학습이 거의 균형을 이룬 상태")
elif g_avg_final < prev_avg_final:
    print(f"   ✓ 병목 완화되었으나 여전히 온도가 변위보다 학습 어려움 (작업 난이도 차이)")
else:
    print(f"   ⚠ 개선 필요 (병목 악화)")

print("\n" + "="*100)
