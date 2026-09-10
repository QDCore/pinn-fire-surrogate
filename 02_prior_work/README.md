# 선행연구 코드 (v2 / v3)

평면 구조를 유지한다. 이 스크립트들은 원래 한 디렉터리에서 실행되도록 작성돼
서로를 `import`하므로, 세대별로 폴더를 쪼개면 실행이 깨진다.

## 의존성 뿌리 3개

### `transient_common.py` → **v3 fire scenario** (KIIS Spring 2026)
후속연구의 직계 부모. 가장 중요한 자산.

| 파일 | 역할 |
|:--|:--|
| `transient_common.py` | `CoupledPINN_4D`, Fourier 인코딩, 과도 열전도 잔차, 열탄성 평형 ∇·σ, RAR, NMAE |
| `run_iso834_final.py` / `_v2_fixed.py` | ISO 834 최종 학습 |
| `run_optionA_lbfgs_extended.py` | Option A — Adam→LBFGS |
| `run_optionAB_bc_loss.py` | Option AB — + ISO 834 BC 손실 |
| `run_optionABC_ensemble.py` | Option ABC — + 3-seed 앙상블 (**최종 모델**) |
| `transient_paper2/3_*.py` | 중요도 샘플링 / 동적 가중 |
| `benchmark_fem_vs_pinn.py` | FDM 대비 속도 비교 (49배 근거) |

### `thermal_data_loader.py` + `thermal_pinn_model.py` → **v2 thermal baseline**
`train_phase1~3_*.py`, `strategy_A/B_*.py`, `improvement_v2~v6_*.py`,
`paper1~4_*.py`, `future1/2/4_*.py`, `final_validation.py`

### 로컬 import 없음 — 독립 실행 스크립트
데이터 생성기 (`generate_iso834_cube.py`, `generate_multiface_*.py`) 및
분석·비교 스크립트. 데이터 생성기는 **후속연구 W1에서 4종 화재로 확장할 대상**이다.

## 후속연구에서 재활용할 α/β 기법 후보

| 약점 | 처방 | 참고 파일 |
|:--|:--|:--|
| HC 등 급상승 곡선 오차 | Fire-conditional Fourier | `future1_fourier_tuning.py` |
| 화재 간 손실 불균형 | GradNorm / LRA 동적 가중 | `paper3_dynamic_weighting.py`, `future2_gradnorm.py` |
| 잔차 영역 편향 | Fire-aware RAR | `paper2_importance_sampling.py` |
| 학습 진동·발산 | Causal training / NTK 가중 | `paper4_stability_analysis.py` |
