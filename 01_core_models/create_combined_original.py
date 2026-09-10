"""
정규화 없이 원본 데이터 통합 (Priority 2 v2 - 수정)

목적: 정규화로 인한 스케일 손실 방지
      각 케이스 원본 상태 그대로 병합
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "thermal_fea_synthetic"
OUTPUT_DIR = DATA_DIR / "combined"

CASE_FILES = {
    "case1": DATA_DIR / "case1_block_multiface.csv",
    "case3": DATA_DIR / "case3_uniform_fire_block.csv",
    "case4": DATA_DIR / "case4_uniform_fire_cylinder.csv",
}

OUTPUT_FILE = OUTPUT_DIR / "combined_case1_3_4_original.csv"

print("="*70)
print("🔗 혼합 시나리오 데이터 통합 (정규화 제거)") 
print("="*70)

# 1. 데이터 로드 (정규화 없음)
print("\n📖 원본 데이터 로드 (정규화 ❌):")
df_list = []
for case, file_path in CASE_FILES.items():
    df = pd.read_csv(file_path)
    print(f"  {case}: {len(df)} rows")
    print(f"    온도: {df['T'].min():.2f} ~ {df['T'].max():.2f} K")
    print(f"    변위 std: {df[['ux', 'uy', 'uz']].std().mean():.6f}")
    df_list.append(df)

# 2. 병합 (모든 데이터 그대로)
print("\n🔀 원본 상태로 병합:")
combined_df = pd.concat(df_list, ignore_index=True)
print(f"  총 행: {len(combined_df)}")
print(f"  총 열: {combined_df.columns.tolist()}")

# 3. 저장
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
combined_df.to_csv(OUTPUT_FILE, index=False)
print(f"\n💾 저장: {OUTPUT_FILE}")
print(f"  파일 크기: {OUTPUT_FILE.stat().st_size / 1024:.1f} KB")

print("\n" + "="*70)
print(f"✨ 완료! 훈련 명령:")
print(f"   python train_thermal_with_data.py \\")
print(f"     --data data/thermal_fea_synthetic/combined/combined_case1_3_4_original.csv \\")
print(f"     --epochs 500 --w_physics 0.01 --seed 123")
print("="*70)
