@echo off
setlocal enabledelayedexpansion

cd /d "C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project"

echo.
echo ===============================================
echo Tier 2: Temperature Weight Sweep (5 variants)
echo ===============================================
echo.

set weights=2.0 3.0 4.0 5.0 6.0

for %%w in (%weights%) do (
    echo.
    echo [%%w] Starting: temp_weight_start=%%w
    echo ===============================================
    
    set output_dir=ablation_G2_case3_weight_%%w_seed123
    
    python train_thermal_with_data.py ^
        --data case3_uniform_fire_block.csv ^
        --epochs 500 ^
        --w_physics 0.01 ^
        --patience 100 ^
        --seed 123 ^
        --temp_weight_start %%w ^
        --temp_weight_end 1.0 ^
        --output_dir !output_dir!
    
    if errorlevel 1 (
        echo [!!] ERROR: Weight %%w failed
    ) else (
        python -c "import pandas as pd; df=pd.read_csv('04_outputs/v3_fire_scenario/!output_dir!/training_log.csv'); last=df.iloc[-1]; print(f'[OK] Epochs: {int(last[\"epoch\"])} | Temp: {float(last[\"val_T_nmae\"])*100:.2f}%% | Disp: {float(last[\"val_u_nmae\"])*100:.2f}%%')"
    )
)

echo.
echo ===============================================
echo Tier 2 Complete!
echo ===============================================
