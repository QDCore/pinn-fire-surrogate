# PINN 열-기계 연성 연구

> **현재 목표: 후속연구 완성** — 4종 표준 화재 곡선을 단일 파라메트릭 PINN으로 처리
> 작업 공간은 [`01_followup/`](01_followup/)

---

## 프로젝트 현황

연구는 세 세대로 진행됐다. **후속연구(4세대)가 개요만 작성된 채 중단된 상태**이며, 이것이 현재 마무리 대상이다.

| 세대 | 시기 | 내용 | 상태 |
|:--|:--|:--|:--|
| **v1** deforming_plate | 2025-11 | 외력에 의한 변형·응력 예측. MeshGraphNets 데이터셋 | 🗄️ KIIS 추계 발표 후 폐기 |
| **v2** thermal baseline | 2025-12 ~ 2026-03 | 열-기계 연성 PINN 도입. case1~4, phase1~3, ablation | ✅ 완료 |
| **v3** fire scenario | 2026-03 ~ 2026-04 | ISO 834 화재곡선 + 4D 시공간. Fourier·RAR·LBFGS·앙상블 | ✅ **KIIS Spring 2026 논문** |
| **v4** 후속연구 | 2026-06 ~ | 4종 화재 파라메트릭 + LOO 일반화 | ⏸️ **개요만, 중단** |

### v3 (선행연구) 달성 지표
- 검증 결합 NMAE **0.0562%** (T 0.079%, u 0.033%)
- FDM 대비 **49배** 가속 (N=1,000 query)
- 한계: 단일 화재·단일 형상·단일 물성 → 조건이 바뀌면 전체 재학습 필요

### v4 (후속연구) 목표
그 한계의 해소. ISO 834 / ASTM E119 / HC / RWS 4종을 **한 모델로** 처리하고,
학습하지 않은 화재 곡선까지 외삽(leave-one-fire-out)되는지 검증한다.
자세한 계획: [`01_followup/후속연구_개요.md`](01_followup/후속연구_개요.md)

---

## 폴더 구조

```
├── 01_followup/         ★ 후속연구 작업 공간 (여기서 작업)
│   ├── 후속연구_개요.md      연구 계획서 — 시작점
│   ├── src/                  구현 코드
│   ├── data/                 생성 데이터셋
│   └── outputs/              학습 결과
│
├── 02_prior_work/       선행연구 코드 78개 — 재활용 자산
│                        (평면 구조 유지: import 관계 보존을 위해 쪼개지 않음)
│                        세대별 지도는 02_prior_work/README.md
│
├── 03_archive_v1_deform/  폐기된 v1 트랙 (deforming_plate)
├── 04_papers/             논문 초안·발표자료·PPT
├── 05_results/            실험 산출물 (v1/v2/v3별 분리되어 있음)
├── 06_analysis/           분석 스크립트·리포트·실행 로그
├── 00_docs/               설치 가이드·과거 구조 문서
└── data/                  v1용 tfrecord (후속연구에는 불필요)
```

---

## 환경

- **GPU**: RTX 4060 Ti 8GB (CUDA 사용 가능 확인됨)
- **Python**: 3.12
- **TensorFlow 불필요** — 열-기계 트랙은 tfrecord를 쓰지 않는다.
  데이터는 FDM 스크립트로 직접 생성한다 (`02_prior_work/generate_iso834_cube.py`)

```bash
pip install -r requirements.txt
```

> ⚠️ `requirements.txt`에는 v1 잔재(streamlit, opencv 등)가 섞여 있다.
> 후속연구에 실제 필요한 것은 torch / numpy / pandas / matplotlib 뿐이다.

---

## 다음 할 일

후속연구 개요의 10주 일정 중 **W1부터**:

1. **환경 구축** — venv + torch(CUDA)
2. **선행연구 재현 확인** — `generate_iso834_cube.py` 실행 → CSV 생성 → 짧은 학습으로 파이프라인 생존 확인
3. **W1** — `generate_multifire_dataset.py`: 4종 화재 곡선 합성 데이터 48,000점

핵심 재활용 자산:
- `02_prior_work/transient_common.py` — `CoupledPINN_4D`, 과도 열전도 잔차, 열탄성 평형 ∇·σ, NMAE 평가
- `02_prior_work/run_optionABC_ensemble.py` — Adam→LBFGS + 3-seed 앙상블 학습 루프
- `02_prior_work/generate_iso834_cube.py` — FDM 데이터 생성기 (W1에서 4종으로 확장)

---

## 주의사항

- **데이터 CSV가 없다.** `data/thermal_fea_synthetic/*.csv`는 Drive 백업에 포함되지 않았다.
  단, 생성 스크립트가 있으므로 언제든 재생성 가능하다.
- **v1 트랙의 옛 논문 수치(R² 0.9987, FEM 7.2배 등)는 근거가 확인되지 않았다.**
  v3 지표(NMAE 0.0562%)는 실험 로그가 남아 있어 신뢰 가능하다.
- 원본 로컬 사본은 소실됐고 Drive 백업에서 복구했다. git 이력의 첫 커밋이 복구 직후 원본 상태다.
