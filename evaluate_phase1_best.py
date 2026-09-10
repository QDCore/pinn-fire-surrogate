import pandas as pd
from pathlib import Path

# Phase 1 best model 평가
phase1_dir = Path("04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123")
log_path = phase1_dir / "training_log.csv"

# training_log 읽기
df = pd.read_csv(log_path)

# 최고 성능 epoch과 값 추출
best_idx = df['val_T_nmae'].idxmin()
best_epoch = df.loc[best_idx, 'epoch']
best_nmae = df.loc[best_idx, 'val_T_nmae']
best_nmse = df.loc[best_idx, 'val_T_nmse']
best_E = df.loc[best_idx, 'E']
best_nu = df.loc[best_idx, 'nu']
best_alpha = df.loc[best_idx, 'alpha']
best_k = df.loc[best_idx, 'k']

print("\n" + "=" * 60)
print("Phase 1 - Best Model Analysis")
print("=" * 60)
print(f"\n최고 성능 Epoch: {int(best_epoch)}")
print(f"Temperature NMAE: {best_nmae:.4f} (= {best_nmae*100:.2f}%)")
print(f"Temperature NMSE: {best_nmse:.4f}")
print(f"\n물리 상수 (Epoch {int(best_epoch)}):")
print(f"  E:     {best_E:.2e} Pa ({best_E/1e9:.1f} GPa)")
print(f"  ν:     {best_nu:.4f}")
print(f"  α:     {best_alpha:.2e} /K")
print(f"  k:     {best_k:.2f} W/(m·K)")

print(f"\n정확한 성능 궤적:")
print(df[['epoch', 'val_T_nmae', 'E', 'nu', 'alpha', 'k']].to_string(index=False))

# 최고 대비 악화율
final_nmae = df[df['epoch'] == 200]['val_T_nmae'].values[0]
degradation = ((final_nmae - best_nmae) / best_nmae) * 100
print(f"\n 결과:")
print(f"  Epoch 50 (최고):     {best_nmae*100:.2f}%")
print(f"  Epoch 200 (최종):    {final_nmae*100:.2f}%")
print(f"  저하: +{degradation:.2f}%")
