import torch
import pandas as pd

# Phase 1 체크포인트 로드
cp = torch.load('04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123/checkpoints/best_model.pt')
df = pd.read_csv('04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123/training_log.csv')

print('='*70)
print('Phase 1 물리 상수 분석')
print('='*70)
print()

# 최종 에포크의 물리 상수
last = df.iloc[-1]
print('최고 성능 에포크 (Epoch 200):')
E = float(last['E'])
nu = float(last['nu'])
alpha = float(last['alpha'])
k = float(last['k'])

print(f'  E (Young modulus): {E:.3e} Pa')
print(f'  ν (Poisson ratio): {nu:.6f}')
print(f'  α (Thermal expansion): {alpha:.3e} /K')
print(f'  k (Thermal conductivity): {k:.3e} W/(m·K)')
print()

# 강재(Steel) 표준값
print('강재(Steel) 참고값:')
print(f'  E: ~2.1e+11 Pa (210 GPa)')
print(f'  ν: ~0.30')
print(f'  α: ~1.2e-05 /K')
print(f'  k: ~50 W/(m·K)')
print()

# 오차 계산
E_error = abs(E - 2.1e11) / 2.1e11 * 100
nu_error = abs(nu - 0.30) / 0.30 * 100
alpha_error = abs(alpha - 1.2e-05) / 1.2e-05 * 100
k_error = abs(k - 50) / 50 * 100

print('오차:')
print(f'  E 오차: {E_error:.1f}%')
print(f'  ν 오차: {nu_error:.1f}%')
print(f'  α 오차: {alpha_error:.1f}%')
print(f'  k 오차: {k_error:.1f}%')
print()

print('성능:')
temp_nmae = float(last['val_T_nmae'])
disp_nmae = float(last['val_u_nmae'])
print(f'  온도 NMAE: {temp_nmae*100:.2f}%')
print(f'  변위 NMAE: {disp_nmae*100:.2f}%')
print()

# 전체 에포크 진행 추적
print('온도 NMAE 개선 추세:')
print(f'  Epoch 0: {float(df.iloc[0]["val_T_nmae"])*100:.2f}%')
print(f'  Epoch 50: {float(df.iloc[1]["val_T_nmae"])*100:.2f}%')
print(f'  Epoch 100: {float(df.iloc[2]["val_T_nmae"])*100:.2f}%')
print(f'  Epoch 150: {float(df.iloc[3]["val_T_nmae"])*100:.2f}%')
print(f'  Epoch 200: {float(df.iloc[4]["val_T_nmae"])*100:.2f}%')
