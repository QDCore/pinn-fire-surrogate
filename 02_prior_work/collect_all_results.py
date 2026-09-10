"""
최종 실험 결과 통합 분석 스크립트
모든 Tier 실험 결과를 수집하고 최고 성능 모델 선정
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

def collect_results():
    """모든 실험 결과 수집"""
    
    base_dir = Path("04_outputs/v3_fire_scenario")
    results = []
    
    # 각 실험 디렉토리
    experiments = {
        # 기준
        "Phase 1 (Reference)": "ablation_G2_case3_phase1_seed123",
        
        # Tier 1
        "Tier 1: Weight 4.0 Replication": "ablation_G2_case3_sweep_4_seed123",
        
        # Tier 2
        "Tier 2a: Weight 2.0": "ablation_G2_case3_weight_2_0_seed123",
        "Tier 2b: Weight 3.0": "ablation_G2_case3_weight_3_0_seed123",
        "Tier 2c: Weight 5.0": "ablation_G2_case3_weight_5_0_seed123",
        "Tier 2d: Weight 6.0": "ablation_G2_case3_weight_6_0_seed123",
        
        # Tier 3
        "Tier 3: Combined (No Norm)": "ablation_G2_combined_original_seed123",
        
        # Tier 4
        "Tier 4a: Case 1 Only": "ablation_G2_case1_only_seed123",
        "Tier 4b: Case 4 Only": "ablation_G2_case4_only_seed123",
    }
    
    phase1_baseline = {
        "name": "Phase 1 (Reference)",
        "temp_nmae": 0.2418,
        "disp_nmae": 0.0797,
        "epochs": 200,
        "status": "reference"
    }
    
    for name, dirname in experiments.items():
        log_file = base_dir / dirname / "training_log.csv"
        
        if log_file.exists():
            try:
                df = pd.read_csv(log_file)
                last = df.iloc[-1]
                
                temp_nmae = float(last["val_T_nmae"])
                disp_nmae = float(last["val_u_nmae"])
                epochs = int(last["epoch"])
                
                # 개선도 계산
                temp_improvement = (temp_nmae - phase1_baseline["temp_nmae"]) / phase1_baseline["temp_nmae"] * 100
                disp_improvement = (disp_nmae - phase1_baseline["disp_nmae"]) / phase1_baseline["disp_nmae"] * 100
                
                results.append({
                    "name": name,
                    "temp_nmae": temp_nmae,
                    "disp_nmae": disp_nmae,
                    "epochs": epochs,
                    "temp_improvement": temp_improvement,
                    "disp_improvement": disp_improvement,
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "name": name,
                    "status": f"error: {str(e)[:50]}"
                })
        else:
            results.append({
                "name": name,
                "status": "not completed"
            })
    
    return results, phase1_baseline

def display_results(results, baseline):
    """결과 표 출력"""
    
    print("\n" + "="*120)
    print("🏆 최종 실험 결과 비교")
    print("="*120 + "\n")
    
    # 성공한 결과만 정렬
    successful = [r for r in results if r["status"] == "success"]
    
    if successful:
        # 온도 NMAE 기준 정렬
        successful_sorted = sorted(successful, key=lambda x: x["temp_nmae"])
        
        print(f"{'순위':<4} {'실험명':<40} {'Temp NMAE':<15} {'vs Phase1':<15} {'Disp NMAE':<15}")
        print("-" * 120)
        
        for idx, r in enumerate(successful_sorted, 1):
            status = "✅" if r["temp_nmae"] < baseline["temp_nmae"] else "⚠️"
            print(
                f"{idx:<4} {r['name']:<40} {r['temp_nmae']*100:>6.2f}%        "
                f"{r['temp_improvement']:>+7.1f}%         {r['disp_nmae']*100:>6.2f}%"
            )
        
        # 최고 성능
        best = successful_sorted[0]
        print("\n" + "="*120)
        print(f"🥇 최고 성능: {best['name']}")
        print(f"   Temperature: {best['temp_nmae']*100:.2f}% ({best['temp_improvement']:+.1f}% vs Phase 1)")
        print(f"   Displacement: {best['disp_nmae']*100:.2f}% ({best['disp_improvement']:+.1f}%)")
        print(f"   Epochs: {best['epochs']}")
        print("="*120)
        
        return best
    else:
        print("❌ 실패: 완료된 실험이 없습니다 (아직 진행 중)")
        return None

if __name__ == "__main__":
    results, baseline = collect_results()
    best = display_results(results, baseline)
    
    # CSV 저장
    df_results = pd.DataFrame([r for r in results if r["status"] == "success"])
    if not df_results.empty:
        df_results.to_csv("04_outputs/v3_fire_scenario/FINAL_RESULTS.csv", index=False)
        print("\n✅ 최종 결과 저장: FINAL_RESULTS.csv")
