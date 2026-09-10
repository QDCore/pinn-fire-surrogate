# Experiment Series G: 개선된 설정 멀티시드 실험 현황

## 실험 설정

**목표**: 이전 최고 성능(F 실험 0.2314)을 능가하고, 재현성 검증

**공통 설정**:
- 데이터: case2_hollow_cylinder (내벽 300°C, 외벽 50°C, 반경 방향 온도 구배)
- 에포크: 2000 (patience=180으로 조기 종료)
- 배치: 2048
- 모델: 분리 브랜치 (공유trunk + 온도/변위 브랜치)
  - 공유: 5 layers, 256 hidden, Tanh
  - 온도 브랜치: 4 layers, 512 hidden (기본 hidden_dim의 2배)
  - 변위 브랜치: 3 layers, 256 hidden
  - 온도 학습률: 1.5배 배수

**개선사항**:
1. **온도 우선 학습**: 초반 150 epoch는 temp_weight=4.0, 이후 150 epoch에 걸쳐 1.0으로 감쇠
2. **경계층 샘플링**: case2 중공원통의 내/외벽 경계대 (band=12%)를 3배 oversampling
3. **베스트 체크포인트**: val_T_nmae 기준으로 best model 저장, 평가 시 best 사용
4. **조기 종료**: patience=180 (이전 500에서 단축)

## 실행 상태

| 실험 | Seed | 터미널 ID | 상태 | 비고 |
|------|------|----------|------|------|
| G1 | 42 | 7351ca9a | 실행 중 | Epoch 150+ 진행, NMAE 0.2308 |
| G2 | 123 | ceb6d819 | 실행 중 | 백그라운드 시작 |
| G3 | 456 | 60c343a6 | 실행 중 | 백그라운드 시작 |
| G4 | 789 | aed81642 | 실행 중 | Epoch 150에서 손실 폭발 - 모니터링 필요 |

## 기대 성능

- **온도(best_val_T_nmae)**: 이전 평균 0.2322 vs 목표 < 0.231
- **변위(best_val_u_nmae)**: 이전 평균 0.0263, 안정화 유지 기대
- **학습 속도**: 온도 우선 + 경계 oversampling으로 조기 수렴 기대

## 모니터링 방법

### 실시간 진행 확인
```powershell
# G1 실시간 모니터링
Get-Content -Path "defor_project/04_outputs/ablation_G1_case2_improved_seed42/training_log.csv" -Tail 5

# 모든 실험 최신 행 비교
Get-ChildItem "defor_project/04_outputs/ablation_G*_case2*" -Directory | ForEach-Object {
  $log = Join-Path $_.FullName "training_log.csv"
  if (Test-Path $log) {
    Write-Host "[$($_.Name)]"; (Get-Content $log | Select-Object -Last 1)
  }
}
```

### 완료 후 결과 집계
```powershell
python defor_project/07_scripts/summarize_multiseed_case2.py `
  --outputs_dir defor_project/04_outputs `
  --pattern "ablation_G*_case2*" `
  --save_csv defor_project/04_outputs/case2_G_summary.csv
```

## 예상 완료 시간

- G1/G2/G3: ~12-15시간 (2000 epoch, patience 조기 종료 고려 시 ~1200-1400 epoch)
- G4: 모니터링 필요 (손실 폭발 해결 필요)

## 다음 단계

1. **G1~G3 완료 후** (4-6시간): 중간 결과 검토, G4 상태 확인
2. **전체 완료 후** (12-15시간):
   - 결과 집계 및 비교표 생성
   - C/D/E/F/F2 vs G 종합 분석
   - 추가 ablation 필요 여부 판단 (예: boundary_sample_boost 변화)
