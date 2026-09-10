"""
Tier 4: 다른 케이스들 개별 실험

목적: Case 1, 4 단독으로도 Phase 1 수준의 성능 달성 가능?
     또는 특정 케이스만이 좋은 성능을 낼 수 있는지 확인
"""

# Case 1 (균등 열):
echo "Test Case 1 (균등 열 - 낮은 온도):"
cd C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case1_block_multiface.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case1_seed123 2>&1 | Select-Object -Last 20

# Task 2: Case 4 검토
echo ""
echo "Test Case 4 (원통 화재):"
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case4_uniform_fire_cylinder.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case4_seed123 2>&1 | Select-Object -Last 20
