# PINN 열-기계 연성 연구

> **현재 목표: 후속연구 완성** — 4종 표준 화재 곡선을 단일 파라메트릭 PINN으로 처리
> 작업 공간은 [`01_followup/`](01_followup/)

---

## 프로젝트 현황

연구는 네 개로 나뉜다. **발표로 마무리된 것이 2개**, 초안만 남은 것이 1개,
그리고 **개요만 쓰고 중단된 후속연구 1개**가 현재 마무리 대상이다.

| # | 연구 | 시기 | 논문 | 발표 | 상태 |
|:--|:--|:--|:--|:--|:--|
| **1** | deforming_plate — 외력에 의한 변형·응력 예측 | 2025-11 | 학술대회 논문 | PPT·프로그램북·복명서 | ✅ **KIIS 추계 2025 발표로 마무리** |
| **2** | 열-기계 연성 — Z-score 정규화·CosineAnnealingLR | ~2026-04 | 초안 5종(동일 논문) | ❌ 없음 | ⚠️ **초안만.** 성과는 연구 3에 흡수됨 |
| **3** | 열-기계 연성 — ISO 834·동적 손실 가중·RAR | 2026-04 | `논문_원본.hwpx` (Vol.36 No.1) | PPT 13장 + GIF | ✅ **KIIS Spring 2026 발표로 마무리**<br>※ 확장 원고는 미투고 |
| **4** | 파라메트릭 — 4종 표준 화재 + LOO 일반화 | 2026-06~ | ❌ | ❌ | ⏸️ **개요만, 중단 ← 현재 목표** |

> 연구 1의 코드는 후속 트랙에서 완전히 다른 모델로 대체됐지만,
> **연구 자체는 발표로 마무리된 것**이다. 코드가 폐기된 것과 연구가 미완인 것은 다르다.

> 연구 2는 발표하지 않았다(본인 확인). 다만 이 연구의 핵심 성과인
> Z-score 정규화는 연구 3의 `load_4d_dataset`에 그대로 들어가 있어, 준비 단계로 흡수된 것으로 보인다.

### 연구 3 (직전 선행연구) 달성 지표

**게재본 기준** — KIIS Spring Conference 2026, Vol. 36, No. 1
공식 게재·발표된 값. **이력·외부 인용에는 이 수치를 쓴다.**
- 검증 NMAE **0.0915%**
- 한계: 단일 화재·단일 형상·단일 물성 → 조건이 바뀌면 전체 재학습 필요

**미투고 확장본** — `04_papers/study3_kiis_2026_spring/paper_draft/paper_draft.md` (2026-04-29)
발표 이후 앙상블·벤치마크를 추가해 확장한 원고. **어디에도 게재되지 않았다.**
- 3-seed 앙상블 결합 NMAE 0.0562% (T 0.079%, u 0.033%), 단일 시드 재현성 CV 0.87%
- FDM 대비 49배 가속 (N=1,000 query)
- ⚠️ 발표 논문에 없는 수치다. 이력·외부 인용에 쓰지 말 것.
- 다만 원고 자체는 거의 완성돼 있어 **투고 가능한 상태**다 → 마무리 안 된 항목 하나 더

### 연구 4 (현재 목표)
그 한계의 해소. ISO 834 / ASTM E119 / HC / RWS 4종을 **한 모델로** 처리하고,
학습하지 않은 화재 곡선까지 외삽(leave-one-fire-out)되는지 검증한다.
계획: [`01_followup/후속연구_개요.md`](01_followup/후속연구_개요.md)

---

> 두 발표 논문의 서지정보·인용형식·공식 URL은 [`04_papers/PUBLICATIONS.md`](04_papers/PUBLICATIONS.md)에
> 정리돼 있다 (2026-09-10 학회 페이지에서 직접 확인).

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
├── 03_study1_deform_plate/  연구 1 코드 (발표 완료, 코드는 대체됨)
├── 04_papers/             연구별 논문·발표자료
│   ├── study1_kiis_2025_fall/       ⚠️ 자료 소실 — NOTE.md 참조
│   ├── study2_thermal_baseline_초안만/
│   └── study3_kiis_2026_spring/     논문 원본 + PPT 13장
├── 05_results/            실험 산출물 (연구별로 분리되어 있음)
├── 06_analysis/           분석 스크립트·리포트·실행 로그
├── 00_docs/               설치 가이드·과거 구조 문서
└── data/                  연구 1용 tfrecord (후속연구에는 불필요)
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

## 진행 현황 (2026-09-11)

| 단계 | 상태 |
|:--|:--|
| 환경 구축 | ✅ `.venv` + torch 2.14.0+cu126, RTX 4060 Ti |
| 선행연구 재현 검증 | ✅ 논문 대비 4~6% 이내 일치 → [`01_followup/REPRODUCTION.md`](01_followup/REPRODUCTION.md) |
| **W1** 4종 화재 데이터 | ✅ 48,000점 생성 → `01_followup/src/generate_multifire_dataset.py` |
| **W2** `CoupledPINN_4D_Param` + D₀ baseline | ✅ 4종 평균 결합 NMAE **0.0754%** (ISO 834 0.0807%, 단일 화재 모델 0.0896%보다 좋음) → [`01_followup/D0_REPORT.md`](01_followup/D0_REPORT.md) |
| D₀ LOO 일반화 (4회) | ⬜ 대기 — 실행 여부 결정 필요 (약 3~4시간) |
| W3~W10 | ⬜ |

### 재현 검증 요약
- 데이터 생성: 논문과 완전 일치 (dt=0.3544s, 1693 step, N=12,000)
- 단일 seed 평균 결합 NMAE **0.0875%** (논문 0.0915%)
- 3-seed 앙상블 결합 NMAE **0.0529%** (확장 원고 0.0562%)
- → 후속연구 baseline 기준선: 0.0875% (단일) / 0.0529% (앙상블)

## 다음 할 일

1. **D₀ LOO 4회** — 화재 하나씩 빼고 학습해 외삽 성능 측정 (`run_optionD0_baseline.py --holdout <화재>`)
2. **W3 진단 → α 기법 선정** — 후보: 물리 잔차의 좌표 스케일 정합 / HC 초기 구간 대응 / LBFGS 연장
   (근거는 [`01_followup/D0_REPORT.md`](01_followup/D0_REPORT.md) 6·8절)

핵심 재활용 자산:
- `02_prior_work/transient_common.py` — `CoupledPINN_4D`, 과도 열전도 잔차, 열탄성 평형 ∇·σ, NMAE 평가
- `02_prior_work/run_optionABC_ensemble.py` — Adam→LBFGS + 3-seed 앙상블 학습 루프
- `02_prior_work/generate_iso834_cube.py` — FDM 데이터 생성기 (W1에서 4종으로 확장)

---

## 주의사항

- **데이터 CSV가 없다.** `data/thermal_fea_synthetic/*.csv`는 Drive 백업에 포함되지 않았다.
  단, 생성 스크립트가 있으므로 언제든 재생성 가능하다.
- **연구 1의 옛 논문 수치(R² 0.9987, FEM 7.2배 등)는 근거가 확인되지 않았다.**
  연구 3 지표(NMAE 0.0562%)는 실험 로그가 남아 있어 신뢰 가능하다.
- 원본 로컬 사본은 소실됐고 Drive 백업에서 복구했다. git 이력의 첫 커밋이 복구 직후 원본 상태다.
