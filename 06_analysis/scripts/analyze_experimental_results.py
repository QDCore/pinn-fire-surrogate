#!/usr/bin/env python3
"""
열변형 PINN 모델 종합 성능 분석
"""

import pandas as pd
import numpy as np
import os

cases = {
    'Case1 (블록 다면 가열)': 'defor_project/04_outputs/ablation_G2_case1_improved_seed123/training_log.csv',
    'Case2 (중공 원통 - 기준)': 'defor_project/04_outputs/ablation_G2_case2_improved_seed123/training_log.csv',
    'Case3 (화재-블록)': 'defor_project/04_outputs/ablation_G2_case3_uniform_fire_seed123/training_log.csv',
    'Case4 (화재-원통)': 'defor_project/04_outputs/ablation_G2_case4_uniform_fire_cylinder_seed123/training_log.csv',
}

print('='*100)
print('열변형 PINN 모델 성능 종합 분석')
print('설정: G2 (동적 온도 가중치 + 분리 브랜치)')
print('='*100)

results_summary = []

for case_name, log_path in cases.items():
    if not os.path.exists(log_path):
        print(f'\n❌ {case_name}: 파일 없음 ({log_path})')
        continue
        
    df = pd.read_csv(log_path)
    print(f'\n\n### {case_name} ###')
    print(f'   전체 에포크: {len(df)}')
    
    # 최종 상태
    last = df.iloc[-1]
    print(f'\n   [최종 상태 (Epoch {int(last["epoch"])})]')
    print(f'   - Train Loss: {last["train_loss"]:.4f}')
    print(f'   - Val T NMAE: {last["val_T_nmae"]:.6f}')
    print(f'   - Val u NMAE: {last["val_u_nmae"]:.6f}')
    print(f'   - T/u 비율: {last["val_T_nmae"]/last["val_u_nmae"]:.2f}x')
    
    # 최고 성능
    best_idx = df['val_T_nmae'].idxmin()
    best = df.iloc[best_idx]
    print(f'\n   [최고 성능 (Epoch {int(best["epoch"])} - val_T_nmae 기준)]')
    print(f'   - Val T NMAE: {best["val_T_nmae"]:.6f}')
    print(f'   - Val u NMAE: {best["val_u_nmae"]:.6f}')
    print(f'   - T/u 비율: {best["val_T_nmae"]/best["val_u_nmae"]:.2f}x')
    
    # 수렴 추이
    if len(df) > 20:
        early_avg_T = df.iloc[:10]['val_T_nmae'].mean()
        late_avg_T = df.iloc[-10:]['val_T_nmae'].mean()
        improvement = (early_avg_T - late_avg_T) / early_avg_T * 100
        print(f'\n   [수렴 추이]')
        print(f'   - 초기 10 에포크 평균 T NMAE: {early_avg_T:.6f}')
        print(f'   - 최후 10 에포크 평균 T NMAE: {late_avg_T:.6f}')
        print(f'   - 개선율: {improvement:.1f}%')
    
    # 불안정성 지표
    val_T_std = df['val_T_nmae'].std()
    val_u_std = df['val_u_nmae'].std()
    print(f'\n   [안정성 지표]')
    print(f'   - Val T 표준편차: {val_T_std:.6f}')
    print(f'   - Val u 표준편차: {val_u_std:.6f}')
    
    results_summary.append({
        'Case': case_name.split('(')[0].strip(),
        'Epochs': len(df),
        'Final_T_NMAE': last['val_T_nmae'],
        'Final_u_NMAE': last['val_u_nmae'],
        'Best_T_NMAE': best['val_T_nmae'],
        'T_u_Ratio': last['val_T_nmae'] / last['val_u_nmae'],
    })

print('\n' + '='*100)
print('케이스 간 비교 요약')
print('='*100)

summary_df = pd.DataFrame(results_summary)
print('\n' + summary_df.to_string(index=False))

print('\n' + '='*100)
print('주요 관찰 사항 및 개선 권고')
print('='*100)

# 분석
avg_T = summary_df['Final_T_NMAE'].mean()
avg_u = summary_df['Final_u_NMAE'].mean()
avg_ratio = summary_df['T_u_Ratio'].mean()

print(f'\n1. 온도-변위 학습 불균형 현황')
print(f'   - 전체 평균 T NMAE: {avg_T:.6f}')
print(f'   - 전체 평균 u NMAE: {avg_u:.6f}')
print(f'   - 평균 불균형 비율: {avg_ratio:.2f}x')
print(f'   - 평가: {"✓ 균형 양호 (<2x)" if avg_ratio < 2.0 else "⚠ 개선 필요 (>2x)"}')

print(f'\n2. 케이스별 특징')
for idx, row in summary_df.iterrows():
    ratio = row['T_u_Ratio']
    status = '✓' if ratio < 2.0 else '⚠'
    print(f'   {status} {row["Case"]}: T/u={ratio:.2f}x, T_NMAE={row["Final_T_NMAE"]:.6f}')

print(f'\n3. 화재 시나리오 성능')
fire_cases = summary_df[summary_df['Case'].str.contains('화재|Case3|Case4')]
if len(fire_cases) > 0:
    print(f'   - 화재 케이스 평균 T NMAE: {fire_cases["Final_T_NMAE"].mean():.6f}')
    print(f'   - 화재 케이스 평균 u NMAE: {fire_cases["Final_u_NMAE"].mean():.6f}')
    print(f'   - 기준 케이스 대비 성능:')
    baseline_T = summary_df[summary_df['Case'].str.contains('Case2')]['Final_T_NMAE'].values
    if len(baseline_T) > 0:
        diff_pct = (fire_cases["Final_T_NMAE"].mean() - baseline_T[0]) / baseline_T[0] * 100
        print(f'     T 성능 차이: {diff_pct:+.1f}%')

print('\n' + '='*100)
