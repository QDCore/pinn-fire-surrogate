#!/usr/bin/env python3
"""Phase 1 개선 직렬 실행 - 간단 버전"""
import os
import sys
import time
from datetime import datetime

os.chdir(r'c:\Users\moonsunggyun\Desktop\defor_Current_Task')

cases = [
    ('Case1', 'defor_project/data/thermal_fea_synthetic/case1_block_multiface.csv', 'ablation_G2_case1_phase1_seed123', 400, 0.1),
    ('Case2', 'defor_project/data/thermal_fea_synthetic/case2_hollow_cylinder.csv', 'ablation_G2_case2_phase1_seed123', 400, 0.1),
    ('Case3', 'defor_project/data/thermal_fea_synthetic/case3_uniform_fire_block.csv', 'ablation_G2_case3_phase1_seed123', 400, 0.01),
    ('Case4', 'defor_project/data/thermal_fea_synthetic/case4_uniform_fire_cylinder.csv', 'ablation_G2_case4_phase1_seed123', 300, 0.01),
]

print('\n' + '='*80)
print('Phase 1 Improvement: Batch Retraining')
print('='*80)
print(f'\nStart: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
print('\nSettings:')
print('  - patience: 180 -> 100')
print('  - physics_weight: 0.1 -> 0.01 (Case3, Case4)')
print('  - seed: 123')

start_total = time.time()
results = []

for i, (name, data_path, output_dir, epochs, w_physics) in enumerate(cases, 1):
    print(f'\n[{i}/4] Training {name}...')
    print(f'      epochs={epochs}, w_physics={w_physics}')
    
    cmd = f'''python defor_project/01_core_models/train_thermal_with_data.py \
        --data {data_path} \
        --output_dir defor_project/04_outputs/{output_dir} \
        --epochs {epochs} \
        --batch_size 256 \
        --w_physics {w_physics} \
        --patience 100 \
        --separate_branches \
        --shared_layers 5 \
        --temp_layers 4 \
        --disp_layers 3 \
        --temp_hidden_dim 512 \
        --disp_hidden_dim 256 \
        --seed 123'''
    
    start = time.time()
    ret = os.system(cmd)
    elapsed = time.time() - start
    
    status = 'OK' if ret == 0 else 'FAILED'
    results.append((name, status, elapsed))
    print(f'  -> {status} ({elapsed:.0f}s)')

total = time.time() - start_total

print('\n' + '='*80)
print('Results Summary:')
print('='*80)
for name, status, elapsed in results:
    print(f'  {name}: {status} ({elapsed:.0f}s)')

print(f'\nTotal time: {total:.0f}s ({total/3600:.1f}h)')
print(f'End: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
print('='*80 + '\n')
