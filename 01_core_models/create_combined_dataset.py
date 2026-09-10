"""
다중 시나리오 데이터 통합 스크립트 (Priority 2)

목적: Case 1, 3, 4 데이터 병합으로 물리 신호 강화
      E, α 파라미터 동시 개선 목표

사용법:
  python create_combined_dataset.py
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────── 설정 ───────────────────

DATA_DIR = Path(__file__).parent.parent / "data" / "thermal_fea_synthetic"
OUTPUT_DIR = DATA_DIR / "combined"

CASE_FILES = {
    "case1": DATA_DIR / "case1_block_multiface.csv",
    "case3": DATA_DIR / "case3_uniform_fire_block.csv",
    "case4": DATA_DIR / "case4_uniform_fire_cylinder.csv",
}

OUTPUT_FILE = OUTPUT_DIR / "combined_case1_3_4.csv"

# ─────────────────── 메인 함수 ───────────────────

def load_data(file_path):
    """CSV 데이터 로드"""
    print(f"📖 로드: {file_path.name}")
    df = pd.read_csv(file_path)
    print(f"   • 행: {len(df)}")
    print(f"   • 열: {list(df.columns)}")
    return df


def normalize_data(df, case_name):
    """각 케이스별로 정규화 (0-1 범위)
    
    주의: 각 케이스의 좌표, 온도, 변위가 다르므로 독립적으로 정규화
    """
    df_norm = df.copy()
    
    # 좌표 정규화 (x, y, z)
    for col in ['x', 'y', 'z']:
        if col in df_norm.columns:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            if max_val > min_val:
                df_norm[col] = (df_norm[col] - min_val) / (max_val - min_val)
    
    # 온도 정규화 (T)
    if 'T' in df_norm.columns:
        min_T = df_norm['T'].min()
        max_T = df_norm['T'].max()
        if max_T > min_T:
            df_norm['T'] = (df_norm['T'] - min_T) / (max_T - min_T)
    
    # 변위 정규화 (ux, uy, uz)
    for col in ['ux', 'uy', 'uz']:
        if col in df_norm.columns:
            max_u = df_norm[col].abs().max()
            if max_u > 0:
                df_norm[col] = df_norm[col] / max_u
    
    print(f"   ✅ 정규화 완료 ({case_name})")
    return df_norm


def check_consistency(df_list, case_names):
    """데이터 일관성 확인"""
    print("\n📋 일관성 확인:")
    
    all_cols = set()
    for df in df_list:
        all_cols.update(df.columns)
    
    print(f"   전체 열: {sorted(all_cols)}")
    
    for i, (df, case) in enumerate(zip(df_list, case_names)):
        print(f"   {case}: {len(df)} rows, {list(df.columns)}")
    
    return all_cols


def combine_datasets(df_list, case_names):
    """데이터 병합 (모든 케이스를 수직으로 쌓기)"""
    print("\n🔀 데이터 병합 중...")
    
    # 공통 열만 선택
    common_cols = set(df_list[0].columns)
    for df in df_list[1:]:
        common_cols = common_cols.intersection(set(df.columns))
    
    common_cols = sorted(list(common_cols))
    print(f"   공통 열: {common_cols}")
    
    # 각 케이스 데이터 선택 및 병합
    dfs_to_concat = []
    for df, case in zip(df_list, case_names):
        df_sel = df[common_cols].copy()
        df_sel['case'] = case  # 케이스 라벨 추가
        dfs_to_concat.append(df_sel)
        print(f"   {case}: {len(df_sel)} rows")
    
    combined_df = pd.concat(dfs_to_concat, ignore_index=True)
    print(f"\n✅ 병합 완료: 총 {len(combined_df)} rows")
    
    return combined_df


def save_combined_data(df, output_file):
    """병합된 데이터 저장"""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"\n💾 저장: {output_file}")
    print(f"   • 파일 크기: {output_file.stat().st_size / 1024:.1f} KB")
    print(f"   • 행: {len(df)}")
    print(f"   • 열: {len(df.columns)}")
    
    return output_file


def print_summary(df_original, df_combined):
    """요약 정보 출력"""
    print("\n" + "="*70)
    print("📊 통합 완료 요약")
    print("="*70)
    
    print(f"\n원본 데이터:")
    print(f"  Case 1, 3, 4 각각 ~10,000 포인트")
    print(f"  → 약 30,000 포인트 예상")
    
    print(f"\n통합 데이터:")
    print(f"  행: {len(df_combined)}")
    print(f"  열: {df_combined.columns.tolist()}")
    print(f"\n샘플 데이터 (처음 5개 행):")
    print(df_combined.head())
    
    print(f"\n통계:")
    for col in ['T', 'ux', 'uy', 'uz']:
        if col in df_combined.columns:
            print(f"  {col}: min={df_combined[col].min():.4f}, max={df_combined[col].max():.4f}, mean={df_combined[col].mean():.4f}")


def main():
    """메인 실행"""
    print("="*70)
    print("🔗 다중 시나리오 데이터 통합 (Priority 2)")
    print("="*70)
    
    # 1. 파일 확인
    print("\n✅ 데이터 파일 확인:")
    for case, file_path in CASE_FILES.items():
        if file_path.exists():
            print(f"   ✓ {case}: {file_path.name}")
        else:
            print(f"   ✗ {case}: NOT FOUND - {file_path}")
            return None
    
    # 2. 데이터 로드
    print("\n📖 데이터 로드:")
    df_list = []
    case_names = []
    for case, file_path in CASE_FILES.items():
        df = load_data(file_path)
        df_list.append(df)
        case_names.append(case)
    
    # 3. 일관성 확인
    check_consistency(df_list, case_names)
    
    # 4. 정규화
    print("\n🔧 정규화:")
    df_list_norm = []
    for df, case in zip(df_list, case_names):
        df_norm = normalize_data(df, case)
        df_list_norm.append(df_norm)
    
    # 5. 병합
    combined_df = combine_datasets(df_list_norm, case_names)
    
    # 6. 저장
    output_file = save_combined_data(combined_df, OUTPUT_FILE)
    
    # 7. 요약
    print_summary(df_list, combined_df)
    
    print("\n" + "="*70)
    print(f"✨ 완료! 다음명령으로 Priority 2 훈련 시작:")
    print(f"   python train_thermal_with_data.py \\")
    print(f"     --data data/thermal_fea_synthetic/combined/combined_case1_3_4.csv \\")
    print(f"     --epochs 500 --w_physics 0.01 --seed 123 --separate_branches")
    print("="*70)


if __name__ == "__main__":
    main()
