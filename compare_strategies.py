#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
세 가지 전략 비교 및 최종 결과 분석
"""

import pandas as pd
from pathlib import Path

# 실험 결과
results = {
    'Phase 1 (Min-Max + Dynamic)': 23.61,
    'Strategy A (Z-score)': 11.55,
    'Strategy B (Robust)': 4963.85,  # 실패 (불안정)
}

print("\n" + "="*70)
print("최종 실험 결과 비교")
print("="*70)

for model_name, nmae in results.items():
    improvement = (23.61 - nmae) / 23.61 * 100
    status = "✅ 성공" if nmae < 100 else "❌ 실패"
    print(f"{model_name:40s} | NMAE: {nmae:8.2f}% | {status} | 개선: {improvement:+.1f}%")

print("\n" + "="*70)
print("🏆 최고 성능: Strategy A (Z-score 정규화) - 11.55%")
print("="*70)

# strategy_A 로그 확인
strategy_a_log = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_strategy_A_zscore_seed123/training_log.csv")
if strategy_a_log.exists():
    df = pd.read_csv(strategy_a_log)
    print("\nStrategy A 학습 과정:")
    print(df.head(10))
    best_idx = df['val_T_nmae'].idxmin()
    best_epoch = df.loc[best_idx, 'epoch']
    best_nmae = df['val_T_nmae'].min() * 100
    print(f"\n최종 NMAE: {best_nmae:.2f}% (Epoch {best_epoch:.0f})")
else:
    print(f"\n⚠️ 로그 파일을 찾을 수 없습니다: {strategy_a_log}")

print("\n" + "="*70)
print("분석:")
print("  - Strategy A (Z-score): 51.1% 개선 ✓✓✓")
print("  - Strategy B (강화): 불안정 (정규화 문제) ❌")
print("  - 결론: Z-score 정규화가 핵심 개선 요인")
print("="*70)
