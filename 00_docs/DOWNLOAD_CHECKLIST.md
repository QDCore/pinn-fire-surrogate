# Google Drive 다운로드 체크리스트

목적: 로컬 사본이 소실되어 Drive 백업에서 **코드만** 복구한다.
데이터셋(10.9GB)은 DeepMind 원본에서 별도로 받으므로 Drive에서 받지 않는다.

받을 위치: `C:\Users\devmo\Desktop\My_Research\`

---

## 🔴 A. 필수 (없으면 아무것도 못 함)

- [ ] `defor_project/01_core_models/` 폴더 통째로
      - pinn_model.py  ← 모델 정의
      - train_pinn_deform.py  ← 메인 학습 스크립트 (507줄)
      - train_deforming_plate.py
- [ ] `defor_project/09_external_libs/meshgraphnets_torch/` 폴더 통째로
      - dataset_torch.py 가 핵심. tfrecord 로더.
      - 학습 스크립트가 여기서 import 하므로 없으면 즉시 죽음. 빠뜨리기 쉬움!
- [ ] `defor_project/INSTALL.md`
      - torch / tensorflow 버전 확인용
- [ ] `defor_project/validate_dataset.py`
      - 데이터셋 정상 여부 검증. 받은 tfrecord 확인에 바로 씀

## 🟡 B. 강력 추천 (작지만 가치 큼)

- [ ] `defor_project/logs/training_metrics.csv`
      - epoch별 total_loss / data_loss / physics_loss / rmse / E / nu 기록
      - 당시 학습이 실제로 어떻게 수렴했는지 아는 유일한 단서
      - 논문 수치(R² 0.9987 등)의 근거 추적 1순위. 수십 KB.
- [ ] `defor_project/04_outputs/logs_data/`
      - 위 파일이 logs/에 없으면 여기 있을 가능성
- [ ] `defor_project/05_tests/` 의 .py 파일만
      - model_performance_comparison.py, analysis_report.py 등
      - R² / FEM 비교 수치가 어떻게 계산됐는지 확인용
- [ ] `paper_documents/` 폴더
      - paper_stress_deformation_prediction.tex, method_section_korean.md
- [ ] `defor_project/requirements.txt` (존재한다면)
      - 없으면 INSTALL.md 보고 새로 구성
- [ ] `.venv/pyvenv.cfg` (몇 백 바이트) — 파이썬 버전 확인용. 이것만은 받아도 됨
- [ ] `.venv/Lib/site-packages/` 폴더 목록 **스크린샷** (다운로드 X, 눈으로만)
      - `torch-*` / `tensorflow-*` / `numpy-*` 의 버전 확인
      - 폴더명에 버전이 박혀 있음 (예: torch-2.1.0+cu118.dist-info)
      - 같은 조합으로 새 venv를 만들기 위해 필요

## 🟢 C. 선택 (딱 하나만)

- [ ] `defor_project/10_model_checkpoints/checkpoints/` 에서
      **가장 큰 epoch 번호 파일 1개만** (개당 5.5MB)
      - 예: pinn_model_checkpoint_epoch_75.pt
      - ※ 번호가 16보다 크면 꼭 알려줄 것 (학습이 더 진행됐다는 뜻)
      - 전부 받지 말 것

---

## ⛔ D. 받지 말 것

- `data/deforming_plate/*.tfrecord` — 10.9GB. 원본에서 받는 중 / 받을 예정
- `.venv/` 및 `09_external_libs/pytorch-env/` — **파이썬 가상환경. 받지 말 것**
  - venv는 생성 위치의 절대경로가 내부에 박혀 있어 옮기면 깨진다 (이동 전제 설계 아님)
  - CUDA torch 포함 시 2~3GB
  - 표준 방식은 venv 복사가 아니라 requirements.txt로 재설치
- `09_external_libs/deepmind-research/` — 필요하면 git clone
- `visualizations/`, `figures/`, `03_animations/`, `02_simulators/`
- `04_outputs/` 의 이미지·GIF (161개) — 모델 고쳐서 다시 뽑을 것

---

## 팁

- A+B+C 다 합쳐도 **10MB 안 됨**. 한 번에 압축해도 안 깨진다.
- Drive 웹에서 여러 폴더 선택 → 우클릭 → 다운로드 하면 자동으로 zip으로 묶임.
- 압축이 또 깨지면 폴더별로 하나씩 받아도 됨 (개수가 적음).
- A 항목만 먼저 와도 코드 분석·수정 착수 가능. B는 그 다음에 줘도 됨.

---

## 별도 진행 중 (Drive 아님)

- [x] `meta.json` (878 B) — 완료
- [ ] `valid.tfrecord` (793 MB) — 다운로드 중. 이것만으로 학습 시작 가능
- [ ] `test.tfrecord` (806 MB) — 평가 단계에서
- [ ] `train.tfrecord` (9.9 GB) — 본 학습 때. 급하지 않음
