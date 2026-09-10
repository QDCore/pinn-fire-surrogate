#!/usr/bin/env python

"""
Tier 2: 가중치 스윕 통합 실행 및 결과 비교
- weight: 2.0, 3.0, 4.0, 5.0, 6.0
- 각=40-50분, 총 200-250분 예상
"""

import subprocess
import pandas as pd
import time
import json
from pathlib import Path

weights = [2.0, 3.0, 4.0, 5.0, 6.0]
base_cmd = """python 01_core_models/train_thermal_with_data.py \
    --data data/thermal_fea_synthetic/case3_uniform_fire_block.csv \
    --epochs 500 \
    --w_physics 0.01 \
    --patience 100 \
    --seed 123 \
    --temp_weight_start {weight} \
    --temp_weight_end 1.0 \
    --output_dir ablation_G2_case3_weight_{weight}_seed123"""

def run_experiment(weight):
    """Run single weight experiment"""
    print(f"\n{'='*70}")
    print(f"[{weight}] Starting: temp_weight_start={weight}")
    print(f"{'='*70}")
    
    cmd = base_cmd.format(weight=weight)
    output_dir = f"ablation_G2_case3_weight_{weight}_seed123"
    log_file = f"04_outputs/v3_fire_scenario/{output_dir}/training_log.csv"
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, shell=True, capture_output=False)
        elapsed = time.time() - start_time
        
        if result.returncode == 0 and Path(log_file).exists():
            df = pd.read_csv(log_file)
            last = df.iloc[-1]
            print(f"✅ COMPLETED ({elapsed//60:.0f}m {elapsed%60:.0f}s)")
            print(f"   Epochs: {int(last['epoch'])}")
            print(f"   Temp NMAE: {float(last['val_T_nmae'])*100:.2f}%")
            print(f"   Disp NMAE: {float(last['val_u_nmae'])*100:.2f}%")
            return {
                "weight": weight,
                "epochs": int(last['epoch']),
                "temp_nmae": float(last['val_T_nmae']),
                "disp_nmae": float(last['val_u_nmae']),
                "e_value": float(last['E']),
                "status": "success",
                "time_sec": elapsed
            }
        else:
            print(f"❌ FAILED")
            return {"weight": weight, "status": "failed"}
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return {"weight": weight, "status": "error"}

if __name__ == "__main__":
    results = []
    
    print(f"Tier 2: Temperature Weight Sweep")
    print(f"Testing weights: {weights}")
    print(f"Total time: ~200-250 minutes")
    
    # Note: weight 2.0 already started in async terminal
    # Run remaining: 3.0, 4.0, 5.0, 6.0
    for weight in weights[1:]:  # Skip 2.0 (already running)
        result = run_experiment(weight)
        results.append(result)
        
        # Calculate improvement vs Phase 1 baseline
        if result.get("status") == "success":
            phase1_temp = 0.2418
            improvement = (result["temp_nmae"] - phase1_temp) / phase1_temp * 100
            print(f"   vs Phase 1: {improvement:+.1f}%")
    
    # Summary
    print(f"\n{'='*70}")
    print("Tier 2 Summary")
    print(f"{'='*70}")
    
    for r in results:
        if r["status"] == "success":
            print(f"Weight {r['weight']}: Temp {r['temp_nmae']*100:.2f}%")
    
    # Find best
    success_results = [r for r in results if r["status"] == "success"]
    if success_results:
        best = min(success_results, key=lambda x: x["temp_nmae"])
        print(f"\nBest weight: {best['weight']} (Temp {best['temp_nmae']*100:.2f}%)")
