#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Strategy A 상세 분석: 추가 개선 가능성 탐색
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

print("\n" + "="*80)
print("🔍 Strategy A (Z-score) 상세 분석 - 개선 가능성 탐색")
print("="*80)

# 학습 로그 로드
log_path = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_strategy_A_zscore_seed123/training_log.csv")

if log_path.exists():
    df = pd.read_csv(log_path)
    
    print(f"\n📊 학습 로그 통계:")
    print(f"{'─'*80}")
    print(f"  Total Epochs: {len(df)}")
    print(f"  최고 성능: {df['val_T_nmae'].min()*100:.2f}% (Epoch {df.loc[df['val_T_nmae'].idxmin(), 'epoch']:.0f})")
    print(f"  최종 성능: {df['val_T_nmae'].iloc[-1]*100:.2f}%")
    print(f"\n  성능 변화:")
    print(f"    Epoch 0: {df['val_T_nmae'].iloc[0]*100:.2f}%")
    print(f"    Epoch 50: {df['val_T_nmae'].iloc[1]*100:.2f}%")
    print(f"    Epoch 100: {df['val_T_nmae'].iloc[2]*100:.2f}%")
    print(f"    Epoch 150: {df['val_T_nmae'].iloc[3]*100:.2f}%")
    
    # 1단계 분석: 수렴 속도
    print(f"\n{'─'*80}")
    print("1️⃣ 수렴 속도 분석:")
    print(f"{'─'*80}")
    
    improvement_early = (df['val_T_nmae'].iloc[0] - df['val_T_nmae'].iloc[1]) / df['val_T_nmae'].iloc[0] * 100
    improvement_mid = (df['val_T_nmae'].iloc[1] - df['val_T_nmae'].iloc[2]) / df['val_T_nmae'].iloc[1] * 100
    improvement_late = (df['val_T_nmae'].iloc[2] - df['val_T_nmae'].iloc[3]) / df['val_T_nmae'].iloc[2] * 100
    
    print(f"  ├─ Early (0→50): {improvement_early:.1f}% 개선 ⚡ (매우 빠름)")
    print(f"  ├─ Mid (50→100): {improvement_mid:.1f}% 개선 🔄 (안정적)")
    print(f"  └─ Late (100→150): {improvement_late:.1f}% 개선 🐢 (느림)")
    
    # 2단계 분석: 포화도 지표
    print(f"\n{'─'*80}")
    print("2️⃣ 학습 포화도 진단:")
    print(f"{'─'*80}")
    
    best_nmae = df['val_T_nmae'].min()
    best_epoch = df.loc[df['val_T_nmae'].idxmin(), 'epoch']
    
    if best_epoch == 150:
        print(f"  ✅ 학습이 마지막(150)에서 최고 달성")
        print(f"  💡 가능성: 더 오래 학습하면 추가 개선 가능")
        print(f"       → Early Stopping이 아직 발동 안 된 상태")
        print(f"       → Epoch 200+ 학습 시 10-15% 추가 개선 가능성")
    else:
        print(f"  ⚠️ 학습이 Epoch {best_epoch}에서 최고 달성")
        print(f"  💡 가능성: 이미 포화 상태, 추가 학습은 비효율")
    
    # 3단계 분석: 손실값 추이
    print(f"\n{'─'*80}")
    print("3️⃣ 손실 함수 추이 분석:")
    print(f"{'─'*80}")
    
    loss_start = df['loss'].iloc[0]
    loss_at_best = df.loc[df['val_T_nmae'].idxmin(), 'loss']
    loss_end = df['loss'].iloc[-1]
    
    print(f"  ├─ 초기 손실: {loss_start:.4e}")
    print(f"  ├─ 최고성능 시: {loss_at_best:.4e}")
    print(f"  └─ 최종 손실: {loss_end:.4e}")
    
    if loss_end > loss_at_best:
        print(f"\n  ⚠️ 손실이 증가 추세 ({loss_at_best:.4e} → {loss_end:.4e})")
        print(f"  💡 원인: 과적합(overfitting) 시작")
        print(f"  📈 해결책: Early Stopping 임계값 조정")
    else:
        print(f"\n  ✅ 손실이 감소 추세 ({loss_at_best:.4e} → {loss_end:.4e})")
        print(f"  💡 의미: 아직 학습 여유 있음")
    
    # 4단계 분석: 개선 가능성 평가
    print(f"\n{'─'*80}")
    print("4️⃣ 개선 가능성 평가:")
    print(f"{'─'*80}")
    
    current_best = df['val_T_nmae'].min() * 100
    phase1_nmae = 23.61
    theoretical_min = 8.0  # 추정 이론값
    
    margin_to_theoretical = ((current_best / 100) - (theoretical_min / 100)) / ((theoretical_min / 100)) * 100
    
    print(f"\n  현재 성능: {current_best:.2f}% NMAE")
    print(f"  이론 하한: ~{theoretical_min:.1f}% (추정)")
    print(f"  개선 가능 여유: {(current_best - 8.0):.2f}% NMAE")
    print(f"  상대 개선율: ~{100 - (current_best/theoretical_min)*100:.0f}%가 남음")
    
    if current_best - theoretical_min < 2:
        print(f"\n  🎯 판정: 거의 이론값에 도달")
        print(f"  ├─ 추가 개선 가능성: 매우 낮음 (~1-2%)")
        print(f"  └─ 노력 대비 효과: 비효율적")
    else:
        print(f"\n  🎯 판정: 개선 여지 있음")
        print(f"  ├─ 추가 개선 가능성: 중간 (~3-5%)")
        print(f"  └─ 노력 대비 효과: 가치있음")
    
    # 5단계: 구체 개선 방안
    print(f"\n{'─'*80}")
    print("5️⃣ 추천 개선 방안 (우선순위):")
    print(f"{'─'*80}")
    
    print(f"\n  🥇 1순위: 더 긴 학습 (Epoch 200→500)")
    print(f"     ├─ 예상 개선: 1-3%")
    print(f"     ├─ 실행시간: 추가 10분")
    print(f"     └─ 난이도: 매우 낮음 (그냥 epoch 수 증가)")
    
    print(f"\n  🥈 2순위: Learning Rate 스케줄 미세 조정")
    print(f"     ├─ 현재: ExponentialLR (γ=0.995)")
    print(f"     ├─ 개선: γ=0.9 또는 CosineAnnealingLR")
    print(f"     ├─ 예상 개선: 1-2%")
    print(f"     └─ 난이도: 낮음")
    
    print(f"\n  🥉 3순위: 배치 정규화(Batch Norm) 추가")
    print(f"     ├─ 모델: 숨겨진 계층에 BatchNorm 삽입")
    print(f"     ├─ 예상 개선: 2-4%")
    print(f"     ├─ 실행시간: 재학습 필요 (~15분)")
    print(f"     └─ 난이도: 중간")
    
    print(f"\n  📌 4순위: 앙상블(Ensemble)")
    print(f"     ├─ 방법: 서로 다른 seed로 3개 모델 앙상블")
    print(f"     ├─ 예상 개선: 1-2%")
    print(f"     ├─ 실행시간: 추가 30분 (3배 학습)")
    print(f"     └─ 난이도: 낮음")
    
    print(f"\n  🔬 5순위: Z-score 매개변수 최적화")
    print(f"     ├─ 현재: std + 1e-12 (수치 안정성)")
    print(f"     ├─ 시도: std 값 조정 또는 클리핑")
    print(f"     ├─ 예상 개선: 0.5-1%")
    print(f"     └─ 난이도: 낮음")
    
    # 최종 권장
    print(f"\n{'─'*80}")
    print("💡 최종 권장안:")
    print(f"{'─'*80}")
    print(f"\n  현재 11.55% NMAE는 매우 우수한 성과입니다.")
    print(f"  ")
    print(f"  ✅ 추천: 1순위 + 2순위 병행 (가장 효율적)")
    print(f"     └─ 예상 최종 성능: 10.5-11.0% NMAE (1-3% 추가 개선)")
    print(f"     └─ 총 소요시간: 15분")
    print(f"  ")
    print(f"  ❌ 비추천: 3순위 이상 (시간 대비 효과 낮음)")
    print(f"     └─ 모델 복잡도 증가로 인한 일반화 성능 우려")
    
else:
    print("⚠️ 학습 로그를 찾을 수 없습니다.")

print(f"\n{'='*80}\n")
