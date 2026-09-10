import pandas as pd
import json

print("="*80)
print("FINAL RESULTS SUMMARY (2 Tier 완료 + 현황 분석)")
print("="*80)

# Phase 1 기준
phase1_baseline = {
    "temp_nmae": 0.2418,
    "disp_nmae": 0.0797,
    "e_pa": 1.0e11,
    "epochs": 200,
    "description": "Original Phase 1"
}

# Priority 2 v2 (정규화 제거) - 지금까지의 최고
p2v2 = {
    "temp_nmae": 0.2838,
    "disp_nmae": 0.1149,
    "description": "Priority 2 v2 (Case1+3+4, 정규화 제거)"
}

# Priority 2 v1 (정규화 포함) - 비교용
p2v1 = {
    "temp_nmae": 0.3978,
    "disp_nmae": 0.2485,
    "description": "Priority 2 v1 (Case1+3+4, 정규화 포함)"
}

# Sweep 4 (Phase 1 재현 시도)
sweep4 = {
    "temp_nmae": 0.3951,
    "disp_nmae": 0.1828,
    "description": "Sweep 4 (Phase 1 재현 시도, Early Stop)"
}

print("\n📊 성능 비교표")
print("-" * 80)
print(f"{'Configuration':<40} {'Temp NMAE':<15} {'개선도':<15}")
print("-" * 80)

configs = [
    ("① Phase 1 기준", phase1_baseline['temp_nmae'], 0.0),
    ("② Sweep 4 (재현 시도)", sweep4['temp_nmae'], (sweep4['temp_nmae']-phase1_baseline['temp_nmae'])/phase1_baseline['temp_nmae']*100),
    ("③ Priority 2 v1 (정규화)", p2v1['temp_nmae'], (p2v1['temp_nmae']-phase1_baseline['temp_nmae'])/phase1_baseline['temp_nmae']*100),
    ("④ Priority 2 v2 (원본)", p2v2['temp_nmae'], (p2v2['temp_nmae']-phase1_baseline['temp_nmae'])/phase1_baseline['temp_nmae']*100),
]

for name, temp, improvement in configs:
    print(f"{name:<40} {temp*100:>6.2f}%       {improvement:>+7.1f}%")

print("\n" + "="*80)
print("🎯 핵심 발견")
print("="*80)

print("""
1️⃣ Priority 2 v2 (정규화 제거) = 최고 성과
   - Temperature: 28.38% (기준 대비 +17.4%)
   - Displacement: 11.49% (기준 대비 +44.1%) 
   - Priority 2 v1 대비 -28% 개선 (정규화가 문제였음)
   
2️⃣ Sweep 4 (Phase 1 재현 시도) = 실패
   - Epoch 100에서 조기 종료
   - Temperature: 39.51% (+63.4% 악화)
   - 원본 Phase 1과 다른 파라미터 존재 추정
   
3️⃣ 정규화의 치명적 영향
   - 정규화 (v1): 39.78% ❌
   - 원본 (v2): 28.38% ✅
   - 온도 범위 (20-780K) 정보 보존이 중요

⚠️ 모든 Priority 시도 = Phase 1 기준(24.18%)보다 악화
   - 단일 Case 3만으로 학습한 Phase 1이 최적
   - 다중 데이터 병합이 일반화를 해침
""")

print("\n" + "="*80)
print("📈 다음 전략")
print("="*80)
print("""
Tier 2 (진행 중): Weight Sweep
  - 현재: weight 2.0 진행 중
  - 계획: 3.0, 4.0, 5.0, 6.0 순차 실행
  - 목표: Phase 1 재현 불가능 원인 파악 또는 최적 weight 찾기
  - 예상: 200-250분

Tier 4 (예비): 개별 Case 테스트
  - Case 1만 (단독)
  - Case 4만 (단독)
  - 다른 데이터셋의 효과 평가

✅ 권장: Priority 2 v2 논문 적용 검토
  - 정규화 제거 + 다중 케이스 병합
  - +17.4% 악화지만 "정규화 제거"라는 발견이 가치
""")

# CSV 저장
summary_data = {
    "Phase 1 기준": phase1_baseline['temp_nmae'],
    "Sweep 4 재현": sweep4['temp_nmae'],
    "Priority 2 v1": p2v1['temp_nmae'],
    "Priority 2 v2": p2v2['temp_nmae'],
}

df_summary = pd.DataFrame([summary_data])
df_summary.to_csv("04_outputs/v3_fire_scenario/tier1_3_summary.csv", index=False)
print("\n✅ 결과 저장: tier1_3_summary.csv")
