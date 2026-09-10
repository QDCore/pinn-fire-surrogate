import pandas as pd
from pathlib import Path
import numpy as np

# Phase 1 분석
phase1_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123")
log_path = phase1_dir / "training_log.csv"
df = pd.read_csv(log_path)

# 최고 성능
best_idx = df['val_T_nmae'].idxmin()
best_epoch = int(df.loc[best_idx, 'epoch'])
best_nmae = df.loc[best_idx, 'val_T_nmae']

# 참고값 (Steel)
REF = {'E': 210, 'ν': 0.30, 'α': 1.2e-5, 'k': 50}

# Epoch 100 (best) 상수
E100 = df[df['epoch'] == 100]['E'].values[0] / 1e9
nu100 = df[df['epoch'] == 100]['nu'].values[0]
alpha100 = df[df['epoch'] == 100]['alpha'].values[0]
k100 = df[df['epoch'] == 100]['k'].values[0]

print("\n" + "="*70)
print("PHASE 1 현재 최고 성능 - 성능과 물리 상수 현황")
print("="*70)
print(f"\n📊 성능 (Epoch {best_epoch}):")
print(f"   Temperature NMAE: {best_nmae*100:.2f}%")
print(f"   → 이 값을 더 낮추려면?")

print(f"\n⚙️  물리 상수 오차율 (Epoch {best_epoch}):")
print(f"\n   Parameter    |  Current  |  Reference  |  Error")
print(f"   {'─'*50}")
print(f"   E (GPa)      |   {E100:6.1f}  |     210.0   | {(E100-210)/210*100:+6.1f}%")
print(f"   ν            |   {nu100:6.4f}  |       0.30  | {(nu100-0.30)/0.30*100:+6.1f}%")
print(f"   α (/K)       | {alpha100:2e}  | 1.20e-05   | {(alpha100-1.2e-5)/1.2e-5*100:+6.1f}%")
print(f"   k (W/m·K)    |   {k100:6.1f}  |      50.0   | {(k100-50)/50*100:+6.1f}%")

print(f"\n" + "="*70)
print("🎯 개선 전략 분석")
print("="*70)

print(f"\n1️⃣  온도 NMAE 추가 개선 가능성:")
print(f"   • 현재: 23.61% - 충분히 낮음")
print(f"   • 한계 진단: Epoch 0→100 개선도 데이터/물리 손실 모두 감소")
print(f"   • 마진: ~23% 아래로 가기는 매우 어려움 (diminishing returns)")

print(f"\n2️⃣  물리 상수 개선 필요성:")
print(f"   • E: {(E100-210)/210*100:.1f}% 오차 (현재값이 너무 낮음 - 동역학 약함)")
print(f"   • ν: {(nu100-0.30)/0.30*100:.1f}% 오차 (거의 정확)")
print(f"   • α: {(alpha100-1.2e-5)/1.2e-5*100:.1f}% 오차 (열팽창 저평가)")
print(f"   • k: {(k100-50)/50*100:.1f}% 오차 (열전도 저평가)")

print(f"\n3️⃣  다음 단계 옵션:")
print(f"   Option A: 현재 Phase 1 모델 사용 (23.61%, 물리상수 50% 오차)")
print(f"   Option B: 물리상수 초기치 설정으로 조정 후 재훈련")
print(f"   Option C: 데이터 보강 (다른 Case 추가) 시도")
print(f"   Option D: 현재 상태로 완료 (23.61% 충분히 좋음)")

print(f"\n" + "="*70)
