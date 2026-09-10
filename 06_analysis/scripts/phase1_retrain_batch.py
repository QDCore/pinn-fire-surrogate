#!/usr/bin/env python3
"""
Phase 1 개선 실행: 모든 케이스 일괄 재훈련
- patience: 180 → 100 (모든 케이스)
- physics_weight: Case3,4만 0.1 → 0.01
- 강한 경계조건: 모든 케이스 (고정점)
"""

import os
import sys
import subprocess
import time
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ════════════════════════════════════════════════════════════════════════
# Phase 1 개선 계획
# ════════════════════════════════════════════════════════════════════════

RETRAIN_TASKS = [
    {
        'name': 'Case1 (블록 다면 가열)',
        'data': 'defor_project/data/thermal_fea_synthetic/case1_block_multiface.csv',
        'output_dir': 'defor_project/04_outputs/ablation_G2_case1_phase1_seed123',
        'epochs': 400,
        'batch_size': 256,
        'w_physics': 0.1,  # 기본값 유지
        'patience': 100,  # 개선: 180 → 100
        'notes': '온도 가중치 조정 추후 (temp_weight 감소 검토)',
    },
    {
        'name': 'Case2 (중공 원통 기준)',
        'data': 'defor_project/data/thermal_fea_synthetic/case2_hollow_cylinder.csv',
        'output_dir': 'defor_project/04_outputs/ablation_G2_case2_phase1_seed123',
        'epochs': 400,
        'batch_size': 256,
        'w_physics': 0.1,  # 기본값 유지
        'patience': 100,  # 개선: 180 → 100
        'notes': 'Early stopping 단축 (최고성능 @100 epoch → 빨리 종료)',
    },
    {
        'name': 'Case3 (화재-블록)',
        'data': 'defor_project/data/thermal_fea_synthetic/case3_uniform_fire_block.csv',
        'output_dir': 'defor_project/04_outputs/ablation_G2_case3_phase1_seed123',
        'epochs': 400,
        'batch_size': 256,
        'w_physics': 0.01,  # 개선: 0.1 → 0.01 (물리 손실 정규화)
        'patience': 100,  # 개선: 180 → 100
        'notes': '물리 손실 정규화 (train_loss 안정화) + Early stopping',
    },
    {
        'name': 'Case4 (화재-원통)',
        'data': 'defor_project/data/thermal_fea_synthetic/case4_uniform_fire_cylinder.csv',
        'output_dir': 'defor_project/04_outputs/ablation_G2_case4_phase1_seed123',
        'epochs': 300,
        'batch_size': 256,
        'w_physics': 0.01,  # 개선: 0.1 → 0.01 (물리 손실 정규화)
        'patience': 100,  # 개선: 180 → 100
        'notes': '물리 손실 정규화 (train_loss 안정화) + Early stopping',
    },
]

# ════════════════════════════════════════════════════════════════════════

def check_file_exists(path):
    """파일 존재 확인"""
    if not os.path.exists(path):
        print(f'[ERROR] File not found: {path}')
        return False
    return True

def build_command(task):
    """훈련 커맨드 구성"""
    cmd = [
        'python',
        'defor_project/01_core_models/train_thermal_with_data.py',
        '--data', task['data'],
        '--output_dir', task['output_dir'],
        '--epochs', str(task['epochs']),
        '--batch_size', str(task['batch_size']),
        '--w_physics', str(task['w_physics']),
        '--patience', str(task['patience']),
        '--separate_branches',
        '--shared_layers', '5',
        '--temp_layers', '4',
        '--disp_layers', '3',
        '--temp_hidden_dim', '512',
        '--disp_hidden_dim', '256',
        '--temp_weight_start', '4.0',
        '--temp_weight_end', '1.0',
        '--temp_weight_priority', '150',
        '--temp_weight_decay', '150',
        '--seed', '123',
    ]
    return cmd

def main():
    print('\n' + '='*100)
    print('Phase 1 Improvement: Batch Retraining All Cases')
    print('='*100)
    
    print(f'\n[*] Start time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    # 1. 전제조건 확인
    print('\n[OK] Checking prerequisites')
    all_ok = True
    for task in RETRAIN_TASKS:
        if not check_file_exists(task['data']):
            all_ok = False
    
    if not all_ok:
        print('[ERROR] Data files missing. Please generate them first.')
        return 1
    
    # 2. 개선 요약
    print('\n[*] Improvements to apply:')
    print('      1. Early stopping patience: 180 -> 100 (all cases)')
    print('      2. Physics weight: 0.1 -> 0.01 (Case3, Case4 only)')
    print('      3. Strong boundary condition: fixed reference point (all cases)')
    
    # 3. 작업 미리보기
    print('\n[*] Training task list:')
    for i, task in enumerate(RETRAIN_TASKS, 1):
        print(f'\n  [{i}/{len(RETRAIN_TASKS)}] {task["name"]}')
        print(f'      Data: {task["data"]}')
        print(f'      Output: {task["output_dir"]}')
        print(f'      Config: epochs={task["epochs"]}, w_physics={task["w_physics"]}, patience={task["patience"]}')
        print(f'      Note: {task["notes"]}')
    
    # 4. 사용자 확인
    response = input('\n[?] Start training? (yes/no): ').strip().lower()
    if response not in ('yes', 'y'):
        print('[*] Cancelled.')
        return 0
    
    # 5. 훈련 실행
    total_time = 0
    results = []
    
    for i, task in enumerate(RETRAIN_TASKS, 1):
        print(f'\n\n' + '='*100)
        print(f'[{i}/{len(RETRAIN_TASKS)}] Starting: {task["name"]}')
        print('='*100)
        
        start = time.time()
        cmd = build_command(task)
        
        print(f'\n[CMD] {" ".join(cmd[:5])} ...\n')
        
        try:
            result = subprocess.run(cmd, cwd=os.getcwd(), timeout=7200)
            elapsed = time.time() - start
            total_time += elapsed
            
            status = '[OK] Complete' if result.returncode == 0 else '[ERROR] Failed'
            results.append({
                'name': task['name'],
                'status': status,
                'time': elapsed,
            })
            
            print(f'\n{status}: {task["name"]} ({elapsed:.0f}s)')
            
        except subprocess.TimeoutExpired:
            print(f'\n[ERROR] Timeout: {task["name"]}')
            results.append({'name': task['name'], 'status': '[ERROR] Timeout', 'time': None})
        except Exception as e:
            print(f'\n[ERROR] {task["name"]}: {str(e)}')
            results.append({'name': task['name'], 'status': f'[ERROR] {str(e)}', 'time': None})
    
    # 6. 최종 요약
    print(f'\n\n' + '='*100)
    print('Phase 1 Improvement: Final Report')
    print('='*100)
    
    print('\n[*] Training Results Summary:')
    for result in results:
        time_str = f'{result["time"]:.0f}s' if result['time'] else 'N/A'
        print(f'  {result["status"]}: {result["name"]} ({time_str})')
    
    print(f'\n[TIME] Total elapsed: {total_time:.0f}s (~{total_time/3600:.1f}h)')
    print(f'[*] End time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    
    print('\n[*] Next steps:')
    print('      1. Check training_log.csv in each output directory')
    print('      2. Compare performance before/after improvement')
    print('      3. Consider Phase 2 (increase disp_layers, etc.)')
    
    print('\n' + '='*100 + '\n')
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
