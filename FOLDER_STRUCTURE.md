# 📁 작업 폴더 구조 가이드

정리된 폴더 구조와 각 폴더의 용도를 설명합니다.

## 📂 루트 레벨

```
defor_Current_Task/
├── README.md                     # 프로젝트 개요
├── FOLDER_STRUCTURE.md           # 이 파일
├── defor_project/                # 🎯 주요 프로젝트 (핵심!)
├── scripts/                      # 📋 분석/훈련 스크립트
├── reports/                      # 📄 실험 보고서
├── experiments/                  # 🧪 실험 결과 폴더
├── figures/                      # 🖼️ 생성된 그래프/이미지
├── papers/                       # 📚 논문 관련 파일
├── visualizations/               # 📊 시각화 HTML/PNG
├── visualization_scripts/        # 🔧 시각화 생성 스크립트
└── .venv/                        # 🐍 Python 가상환경
```

---

## 📋 각 폴더 상세 설명

### 1. **defor_project/** (🎯 핵심 프로젝트)
**용도:** 열변형 PINN 모델의 모든 소스코드

```
defor_project/
├── 01_core_models/          # 모델 정의, 훈련 스크립트
├── 02_simulators/           # FEA 시뮬레이터
├── 03_animations/           # GIF 애니메이션 생성
├── 04_outputs/              # 훈련 결과, 체크포인트, 로그
├── 05_tests/                # 테스트 및 분석 코드
├── 06_documentation/        # 기술 문서
├── 07_scripts/              # 유틸리티 스크립트
└── data/                    # 합성 데이터
```

**주요 파일:**
- `thermal_pinn_model.py`: PINN 모델 정의
- `train_thermal_with_data.py`: 훈련 스크립트 (데이터 + 물리 손실)
- `generate_3d_gif.py`: 변형 시각화 GIF 생성

---

### 2. **scripts/** (📋 분석 및 실행 스크립트)
**용도:** 실험 분석, 모델 훈련, 모니터링

```
scripts/
├── analyze_bottleneck.py          # 온도-변위 병목 분석
├── analyze_experimental_results.py # 성능 비교 분석
├── compare_case2_results.py       # 특정 케이스 상세 비교
├── diagnose_tradeoff.py           # 성능 트레이드오프 분석
├── improvement_strategy.py        # 개선 전략 제안
├── phase1_retrain_batch.py        # Phase 1 개선 일괄 적용
├── phase1_run_simple.py           # 간단한 테스트 실행
└── monitor/                       # 모니터링 스크립트
    ├── monitor_experiment_G.ps1   # 실험 G 모니터링
    ├── monitor_training.ps1       # 훈련 과정 모니터링
    └── run_experiment_G.ps1       # 실험 G 실행
```

**사용 방법:**
```bash
# 성능 분석
python scripts/analyze_experimental_results.py

# 개선 전략 보기
python scripts/improvement_strategy.py

# Phase 1 개선 실행
python scripts/phase1_retrain_batch.py
```

---

### 3. **reports/** (📄 실험 보고서)
**용도:** 분석 결과 및 실험 보고서

```
reports/
├── BOTTLENECK_RESOLUTION_REPORT.md     # 병목 해결 보고서
├── EXPERIMENT_G_STATUS.md              # 실험 G 상태 리포트
└── IMPROVEMENT_RESULTS_REPORT.md       # 개선 결과 보고서
```

---

### 4. **experiments/** (🧪 실험 결과)
**용도:** 특정 실험의 결과 폴더

```
experiments/
└── test_phase1_case1/    # Phase 1 Case1 테스트 결과
```

**생성되는 폴더:**
- Phase 1 재훈련 후 새로운 실험 폴더 추가 예정

---

### 5. **defor_project/04_outputs/** (🎯 훈련 결과)
**용도:** 모델 체크포인트, 훈련 로그, 성능 곡선

각 케이스별 폴더:
```
04_outputs/
├── ablation_G2_case1_improved_seed123/     # Case 1 훈련 결과
├── ablation_G2_case2_improved_seed123/     # Case 2 훈련 결과
├── ablation_G2_case3_uniform_fire_seed123/ # Case 3 훈련 결과
├── ablation_G2_case4_uniform_fire_cylinder_seed123/ # Case 4 훈련 결과
└── 3d_visualizations/                     # GIF 애니메이션
```

---

### 6. **figures/** (🖼️ 생성된 그래프)
**용도:** 논문/프레젠테이션용 그래프 이미지

```
figures/
├── generate_figures.py
└── [생성된 PNG/PDF 파일들]
```

---

### 7. **papers/** (📚 논문 관련)
**용도:** 논문 원문, 프레젠테이션 자료

```
papers/
├── paper_stress_deformation_prediction.tex        # LaTeX 논문
├── presentation_script.txt                       # 발표 스크립트
├── thermal_model_concept_and_result_interpretation.txt
└── thermal_model_one_page_summary.txt
```

---

### 8. **visualizations/** & **visualization_scripts/**
**용도:** 모델 구조 및 결과 시각화

```
visualization_scripts/
├── comprehensive_architecture.py    # 전체 아키텍처 시각화
├── simple_pinn_visualization.py     # 단순 PINN 시각화
└── single_architecture.py           # 개별 모델 시각화

visualizations/
└── visualization_results.html       # 생성된 시각화
```

---

## 🔄 일반적인 작업 흐름

### 1️⃣ 성능 분석
```bash
cd defor_Current_Task
python scripts/analyze_experimental_results.py
# → results 확인 → reports/ 에 저장
```

### 2️⃣ 개선 전략 확인
```bash
python scripts/improvement_strategy.py
```

### 3️⃣ Phase 1 개선 실행
```bash
python scripts/phase1_retrain_batch.py
# → 백그라운드에서 훈련 시작
# → defor_project/04_outputs/ 에 새로운 폴더 생성
```

### 4️⃣ 훈련 진행 모니터링
```bash
# PowerShell
& scripts/monitor/monitor_training.ps1
```

### 5️⃣ 모델 재훈련
```bash
cd defor_project
python 01_core_models/train_thermal_with_data.py \
    --data data/thermal_fea_synthetic/case1_multiface_heating.csv \
    --epochs 400 \
    --output_dir 04_outputs/ablation_G2_case1_retrain
```

---

## 📊 폴더별 파일 개수

| 폴더 | 파일 수 | 설명 |
|------|--------|------|
| scripts/ | 7개 | 분석/훈련 스크립트 |
| scripts/monitor/ | 3개 | 모니터링 스크립트 |
| reports/ | 3개 | 분석 보고서 |
| figures/ | 13개 | 그래프 이미지 |
| papers/ | 4개 | 논문 자료 |
| visualizations/ | 13개 | 시각화 결과 |
| 루트 | 1개 | README.md |

---

## 💡 정리 규칙

### 앞으로 생성될 파일 배치:
- **분석 스크립트** → `scripts/`
- **보고서** → `reports/`
- **실험 폴더** → `experiments/`
- **훈련 결과** → `defor_project/04_outputs/`
- **시각화** → `visualizations/` 또는 `figures/`

### 금지 규칙:
- ❌ 루트 레벨에 `.py` 또는 `.md` 파일 생성 (scripts/ 또는 reports/ 사용)
- ❌ 실험 폴더를 루트에 생성 (experiments/ 사용)

---

## 🚀 빠른 시작

```bash
# 1. 현재 상태 확인
python scripts/analyze_experimental_results.py

# 2. 개선 방안 보기
python scripts/improvement_strategy.py

# 3. Phase 1 개선 실행 (배경에서)
python scripts/phase1_retrain_batch.py &

# 4. 저녁에 결과 확인
python scripts/compare_case2_results.py
```

---

**마지막 정리:** 2026-04-09 오후 1시
