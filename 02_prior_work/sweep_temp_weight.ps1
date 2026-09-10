cd C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project

echo "🚀 가중치 스윕 실험 시작"
echo "기준: Phase 1 (Temp 24.18%, Disp 7.97%) - temp_weight_start=4.0"
echo ""

# Test 1: temp_weight_start = 5.0
echo "Test 1/5: temp_weight_start=5.0..."
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --temp_weight_start 5.0 --temp_weight_end 1.0 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_5_seed123 2>&1 | tail -20

# Test 2: temp_weight_start = 6.0
echo ""
echo "Test 2/5: temp_weight_start=6.0..."
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --temp_weight_start 6.0 --temp_weight_end 1.0 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_6_seed123 2>&1 | tail -20

# Test 3: temp_weight_start = 4.0 (Phase 1 재현)
echo ""
echo "Test 3/5: temp_weight_start=4.0 (Phase 1 재현)..."
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --temp_weight_start 4.0 --temp_weight_end 1.0 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_4_seed123 2>&1 | tail -20

# Test 4: temp_weight_start = 3.0
echo ""
echo "Test 4/5: temp_weight_start=3.0..."
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --temp_weight_start 3.0 --temp_weight_end 1.0 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_3_seed123 2>&1 | tail -20

# Test 5: temp_weight_start = 2.0
echo ""
echo "Test 5/5: temp_weight_start=2.0..."
python 01_core_models/train_thermal_with_data.py --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv --epochs 500 --w_physics 0.01 --patience 100 --seed 123 --temp_weight_start 2.0 --temp_weight_end 1.0 --output_dir 04_outputs/v3_fire_scenario/ablation_G2_case3_sweep_2_seed123 2>&1 | tail -20

echo ""
echo "✅ 스윕 완료!"
