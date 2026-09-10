# 2025년 12월 31일 실험 결과

## 생성 일시
- 2025-12-31

## 포함 내용

### 1. 성능 비교 그래프
- **pinn_vs_traditional_comprehensive.png**: PINN vs 전통적 수치해석 방법 종합 비교
- **pinn_vs_traditional_radar.png**: 레이더 차트 종합 성능 비교
- **training_convergence_comparison.png**: 학습 수렴 곡선 비교

### 2. 학습 결과
- **training_checkpoints/**: 에폭별 모델 체크포인트 (에폭 1-5)
  - pinn_model_checkpoint_epoch_1.pt
  - pinn_model_checkpoint_epoch_2.pt
  - pinn_model_checkpoint_epoch_3.pt (최고 성능)
  - pinn_model_checkpoint_epoch_4.pt
  - pinn_model_checkpoint_epoch_5.pt

- **training_visualizations/**: 학습 과정 시각화
  - epoch_0/: 초기 에폭 시각화
  - training_progress.png: 학습 진행 그래프

- **training_logs/**: 학습 로그 파일

## 학습 설정
- 에폭: 10 (6 에폭까지 완료)
- 배치 크기: 32
- 학습률: 0.002
- GPU: NVIDIA GeForce RTX 4060 Ti
- 학습 시간: 약 15분

## 최종 성능 지표
- Total Loss: 0.000210
- RMSE: 0.003828
- 정확도 (error < 0.002): 30.21%
- Young's Modulus: 1000.00
- Poisson's Ratio: 0.292

## 비교 모델
1. FEM (ANSYS)
2. FDM (Classical)
3. Analytical Solution
4. CNN Baseline
5. 제안 PINN 모델 (본 연구)
