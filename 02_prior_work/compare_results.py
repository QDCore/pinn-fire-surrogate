import pandas as pd

print('='*70)
print('🎯 실험 결과 비교 (Tier 1 & 3)')
print('='*70)

# Phase 1 정확 재현
try:
    df1 = pd.read_csv('04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_4_seed123/training_log.csv')
    last1 = df1.iloc[-1]
    print('\n✅ Phase 1 정확 재현 (temp_weight_start=4.0):')
    print(f'   에포크: {int(last1["epoch"])} (Early Stopping)')
    print(f'   Temperature NMAE: {float(last1["val_T_nmae"]):.4f} = {float(last1["val_T_nmae"])*100:.2f}%')
    print(f'   Displacement NMAE: {float(last1["val_u_nmae"]):.4f} = {float(last1["val_u_nmae"])*100:.2f}%')
    print(f'   E: {float(last1["E"]):.3e} Pa')
except Exception as e:
    print(f'   ❌ 오류: {e}')

# Priority 2 v2 (정규화 없음)
try:
    df2 = pd.read_csv('04_outputs/v3_fire_scenario/ablation_G2_combined_original_seed123/training_log.csv')
    last2 = df2.iloc[-1]
    print('\n✅ Priority 2 v2 (정규화 없음, 원본 Case1+3+4):')
    print(f'   에포크: {int(last2["epoch"])} (완료)')
    print(f'   Temperature NMAE: {float(last2["val_T_nmae"]):.4f}')
    print(f'   Displacement NMAE: {float(last2["val_u_nmae"]):.4f}')
    print(f'   E: {float(last2["E"]):.3e} Pa')
except Exception as e:
    print(f'   ❌ 오류: {e}')

# 기준 (Phase 1 원본)
print('\n📊 기준 (Phase 1 원본):')
print(f'   Temperature NMAE: 0.2418 = 24.18%')
print(f'   Displacement NMAE: 0.0797 = 7.97%')
print(f'   E: ~1.0e+11 Pa (50% of steel)')

print('\n' + '='*70)
print('📈 개선 결과 분석')
print('='*70)

try:
    temp_diff = (float(last1["val_T_nmae"]) - 0.2418) / 0.2418 * 100
    disp_diff = (float(last1["val_u_nmae"]) - 0.0797) / 0.0797 * 100
    print(f'\nPhase 1 재현 vs 기준:')
    print(f'   온도 차이: {temp_diff:+.1f}%')
    print(f'   변위 차이: {disp_diff:+.1f}%')
    
    if temp_diff < 5 and disp_diff < 5:
        print(f'   ✅ 성공! Phase 1 재현 완료')
    else:
        print(f'   ⚠️ 부분 성공 또는 실패')
except:
    pass

try:
    print(f'\nPriority 2 v2 vs 기준:')
    temp_diff2 = (float(last2["val_T_nmae"]) - 0.2418) / 0.2418 * 100
    disp_diff2 = (float(last2["val_u_nmae"]) - 0.0797) / 0.0797 * 100
    print(f'   온도 차이: {temp_diff2:+.1f}%')
    print(f'   변위 차이: {disp_diff2:+.1f}%')
except:
    pass
