================================================================================
PPT 발표자료 폴더 — 사용 안내
논문: 학습 안정성 향상을 위한 동적 손실 가중치 및 중요도 샘플링 기반
       PINN 열-기계 연성 해석 모델
저자: 문성균(동서대), 박승민(제주대)
학회: KIIS Spring Conference 2026
================================================================================

【폴더 구성】

00_README_사용법.txt          — 이 파일 (사용법 안내)
PPT_제작_가이드라인.txt        — Cowork에 전달할 PPT 제작 상세 가이드
논문_원본.hwpx                 — 학회 제출 논문 원본 (참고용)
_generate_figures.py           — 그림 생성 스크립트 (수정/재생성용)

[개념·구조 그림 8개]
fig01_iso834_curve.png         — ISO 834 표준 화재 곡선 + 데이터 스냅샷
fig02_architecture.png          — 4D PINN 아키텍처 도식 (그림 1)
fig03_training_curves.png       — 3-seed 학습 곡선 (실제 학습 로그)
fig04_rar_sampling.png          — RAR 중요도 샘플링 비교 (무작위 vs RAR)
fig05_dynamic_weighting.png     — 동적 손실 가중치 Warmup 스케줄
fig06_results_bar.png           — 최종 결과 비교 Bar chart (Seed별 + Ensemble)
fig07_fem_fdm_pinn_compare.png  — FEM vs FDM vs PINN 도메인 비교
fig08_data_snapshots.png        — 데이터 스냅샷 시점 분포 (Log-spaced)

[시뮬레이션 시각화 5개 — 학습된 모델 실제 예측 결과]
fig09_temperature_evolution.png  — 시간별 온도장 단면 진화 (t=1,60,300,600s)
fig10_cube_deformation_3d.png    — 3D 큐브 열팽창 변형 (변형 배율 x200)
fig11_pinn_vs_fdm.png            — PINN 예측 vs FDM 정답 비교 (z=중앙 단면, 60s)
fig12_surface_center_curve.png   — 표면-사분점-중심점 온도-시간 곡선
fig13_error_heatmap.png          — PINN 절대 오차 공간 분포 (15s/60s/600s)

================================================================================
【슬라이드별 권장 그림 매핑】

슬라이드 3 (연구 배경 — 화재 안전성)
  → 보조 자료 없이 텍스트 위주 (지배 방정식 박스만)

슬라이드 4 (기존 시뮬레이션 한계)
  → fig07_fem_fdm_pinn_compare.png (좌하단 또는 중앙)

슬라이드 5 (PINN 도입 + 한계)
  → fig07 일부 활용 가능

슬라이드 6 (관련 연구)
  → 없음 (텍스트 위주)

슬라이드 7 (제안 모델 아키텍처)
  → fig02_architecture.png (메인)

슬라이드 8 (데이터셋 구성)
  → fig01_iso834_curve.png (좌측)
  → fig08_data_snapshots.png (우측)

슬라이드 9 (손실 함수 설계)
  → 없음 (수식·표 위주)

슬라이드 10 (RAR 중요도 샘플링)
  → fig04_rar_sampling.png (메인)

슬라이드 11 (동적 손실 가중치)
  → fig05_dynamic_weighting.png (메인)

슬라이드 12 (NMAE 정규화)
  → fig03_training_curves.png 활용 가능

슬라이드 13 (학습 전략)
  → fig03_training_curves.png (Adam→L-BFGS 전이 시각화)

슬라이드 14 (실험 결과)
  → fig06_results_bar.png (메인 — 임팩트 슬라이드)

슬라이드 14-A (시뮬레이션 시각화 ① — 신규 추가 권장)
  → fig09_temperature_evolution.png (시간별 온도장 진화)
  → fig10_cube_deformation_3d.png (3D 변형 시각화)

슬라이드 14-B (시뮬레이션 시각화 ② — 신규 추가 권장)
  → fig11_pinn_vs_fdm.png (PINN vs FDM 정확도 시각 증명)
  → fig12_surface_center_curve.png (표면-내부 열전달 곡선)
  → fig13_error_heatmap.png (오차 공간 분포)

슬라이드 15 (결론)
  → 없음 또는 fig06 축소 재사용

================================================================================
【Cowork에게 전달 시】

1. 이 폴더 전체를 Cowork에게 공유
2. 다음 메시지를 함께 전달:

  "PPT_제작_가이드라인.txt에 따라 16:9 PowerPoint 파일을 제작해 주세요.
   각 슬라이드에 매핑된 그림(fig01~fig08)은 같은 폴더에 있습니다.
   00_README_사용법.txt의 '슬라이드별 권장 그림 매핑' 표를 참고하세요.
   디자인 가이드라인의 색상 팔레트(NAVY #1F3A5F, ORANGE #E07B00)를 일관되게 적용해 주세요."

================================================================================
【그림 재생성이 필요한 경우】

색상이나 데이터를 수정하고 싶다면:

  cd "C:\Users\moonsunggyun\Desktop\defor_Current_Task\defor_project\04_outputs\PPT_발표자료"
  python _generate_figures.py

스크립트 상단의 NAVY, ORANGE 등 색상 변수, 또는 각 함수 내부를 수정한 뒤
재실행하면 모든 그림이 다시 생성됩니다.

필요 라이브러리: numpy, pandas, matplotlib, scipy

================================================================================
【참고: 실제 결과 데이터 위치】

학습 로그 / 모델 / 최종 요약:
  04_outputs\v3_fire_scenario\iso834_optionABC_ensemble\
    ├ seed42\training_log.csv  (그림 3 데이터)
    ├ seed123\training_log.csv (그림 3 데이터)
    ├ seed2024\training_log.csv (그림 3 데이터)
    └ final_summary.json        (그림 6 데이터)

원본 시뮬레이션 데이터:
  data\thermal_fea_synthetic\iso834_cube.csv (12,000점)

================================================================================
끝.
================================================================================
