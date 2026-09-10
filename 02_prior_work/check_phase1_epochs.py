import pandas as pd

# 원본 Phase 1
df_phase1 = pd.read_csv('04_outputs/v3_fire_scenario/ablation_G2_case3_phase1_seed123/training_log.csv')
print('원본 Phase 1 (ablation_G2_case3_phase1_seed123):')
print(f'  Total epochs: {len(df_phase1)-1}')
print(f'  Last epoch: {df_phase1.iloc[-1]["epoch"]:.0f}')
print(f'  Final Temp NMAE: {df_phase1.iloc[-1]["val_T_nmae"]:.4f}')
print(f'  temp_weight_start 값: {df_phase1.iloc[0]["temp_loss_weight"]:.1f}')
print()

# sweep_4 (재현 시도)
df_sweep4 = pd.read_csv('04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_4_seed123/training_log.csv')
print('Sweep 4 (재현 시도):')
print(f'  Total epochs: {len(df_sweep4)-1}')
print(f'  Last epoch: {df_sweep4.iloc[-1]["epoch"]:.0f}')
print(f'  Final Temp NMAE: {df_sweep4.iloc[-1]["val_T_nmae"]:.4f}')
print(f'  temp_weight_start 값: {df_sweep4.iloc[0]["temp_loss_weight"]:.1f}')
