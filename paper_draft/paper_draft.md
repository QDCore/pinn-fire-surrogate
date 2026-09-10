# 학습 안정성 향상을 위한 손실 가중치 및 중요도 샘플링 기반 PINN 열-기계 연성 해석 모델

— ISO 834 표준 화재 곡선 적용 정육면체 과도 변형 예측 —

**Author**: Moon Sungkyun
**Affiliation**: (소속 기재)
**Date**: 2026-04-29

---

## Abstract

본 연구는 화재 노출 구조물의 시공간 열-기계 연성 거동을 예측하는 4D Physics-Informed Neural Network(PINN) surrogate 모델을 제안한다. 모든 표면에 ISO 834 표준 화재 곡선을 균일 적용한 정육면체(0.5³ m³)에 대해, 시공간 분리 Fourier 인코딩, 분리 브랜치 출력(T·u), 4-항 결합 손실(데이터 + 과도 열전도 + 열탄성 평형 + 초기조건), 잔차 기반 적응 중요도 샘플링(RAR), Adam→LBFGS 2단계 최적화에 더해 **3-seed 앙상블 평균**을 통합한 프레임워크를 구성하였다. 검증 NMAE는 단일 시드 평균 **0.0915% ± 0.0008%** (CV 0.87%)로 매우 높은 재현성을 확보하였으며, **3-seed 앙상블 예측 평균에서 결합 NMAE 0.0562%** (T 0.079%, u 0.033%)를 달성하였다. 동일 조건의 유한차분법(FDM) 풀이 대비 추론 속도가 N=1,000 query 시 **49배** 빠른 surrogate를 구축하였으며, 자동미분 기반 응력·민감도 분석에 즉시 활용 가능하다.

**Keywords**: PINN, 열-기계 연성, ISO 834, 과도 해석, 손실 가중치, 중요도 샘플링, 앙상블, surrogate

---

## 1. 서론

화재 노출 구조물의 내화 성능 평가는 건축·플랜트 안전 설계의 핵심이며, 수치적으로는 시간 의존 열-기계 연성 PDE 해석을 요구한다. 기존 유한요소법(FEM)·유한차분법(FDM)은 정확도가 높으나 (i) 시나리오마다 재해석이 필요해 매개변수 변경·다중 시점 평가에 비효율적이며, (ii) 격자 의존성으로 임의 좌표·시점 평가 시 보간 오차가 누적된다. Physics-Informed Neural Network(PINN)는 PDE 잔차를 손실 함수에 통합하여 이러한 한계를 보완하는 미분 가능 surrogate 모델로 부상하였다. 그러나 PINN의 다중 손실 학습은 손실 항 간 스케일 불균형, collocation point 무작위성에 따른 학습 진동, 입력 차원 증가에 따른 spectral bias 문제로 학습이 불안정하다. 본 연구는 화재 시뮬레이션의 표준 시간-온도 곡선인 ISO 834를 정육면체에 적용한 시공간 4D 시나리오를 대상으로, 위 세 문제를 동시 완화하는 통합 PINN 프레임워크를 제안하고 정량 검증한다. 특히 학습된 PINN 모델을 동일 시나리오의 FDM 풀이와 정확도·추론 속도 측면에서 직접 비교하여 surrogate로서의 데이터 효용성을 입증한다.

## 2. 관련연구

### 2.1 PINN

PINN은 Raissi et al.(2019)이 제안한 신경망 학습 프레임워크로, 데이터 손실과 PDE 잔차 손실을 결합하여 물리 방정식을 만족하는 신경망 함수를 학습한다. 입력 좌표 $\mathbf{x}$에 대해 자동미분으로 ∇²·∂/∂t 등을 계산하므로 격자 비의존적이며, 한 번 학습된 모델은 임의 좌표에서 즉시 forward 평가만으로 해를 산출할 수 있다. 그러나 단순 MLP+tanh 구조는 spectral bias로 고주파 성분을 늦게 학습하는 한계가 있어, Tancik et al.(2020)의 Fourier feature encoding이나 Wang et al.(2022)의 NTK 기반 가중치 보정이 보완책으로 도입되었다. 4D(시공간) 입력으로의 확장은 학습 난이도를 더욱 증가시키며, 본 연구는 공간·시간 별도 주파수의 Fourier 인코딩으로 이를 완화한다.

### 2.2 PINN의 학습 안정성 — 손실 가중치와 중요도 샘플링

다중 손실 PINN의 핵심 어려움은 항 간 그래디언트 magnitude 불균형이다. 이를 완화하기 위한 동적 가중치 기법으로 Kendall-Gal Uncertainty Weighting(UW)은 각 손실 항에 학습 가능한 분산 $\sigma_i$를 도입하여 자동 균형을 도모하며, Chen et al.(2018)의 GradNorm은 손실별 그래디언트 norm을 기준 값에 정렬한다. Wang-Perdikaris(2022)의 Learning Rate Annealing(LRA)은 손실별 그래디언트 통계를 기반으로 가중치를 EMA 적응시킨다. 한편 collocation point 선택의 효율을 위한 중요도 샘플링으로 Lu et al.(2021)의 Residual Adaptive Refinement(RAR)는 잔차가 큰 영역에 점을 누적 추가하며, Wu et al.(2022)의 RAD는 잔차 비례 확률 분포로 매 epoch 재샘플링한다. 본 연구는 RAR을 4D 화재 시나리오에 적용한다.

## 3. 연구방법

### 3.1 연구환경

학습은 NVIDIA CUDA GPU 환경에서 PyTorch 2.12 + CUDA 12.6을 사용해 수행되었다. Fourier 인코딩, 자동미분 기반 PDE 잔차 계산, Adam→LBFGS 2단계 최적화 모두 PyTorch 표준 API로 구현하였으며, 데이터 생성은 NumPy 기반 명시적 Euler FDM으로 처리하였다. 모델은 약 1.09M 파라미터로 단일 GPU에서 약 13분 내 학습이 완료되며, 3-seed 앙상블은 약 39분 소요되었다.

### 3.2 사용한 데이터셋

ISO 834 화재 노출 정육면체(0.5×0.5×0.5 m³)를 시뮬레이션하여 합성 데이터를 생성하였다. 모든 6면에 ISO 834 표준 시간-온도 곡선
$$T_{surface}(t) = 345 \log_{10}(8t/60+1)+20\ \mathrm{[°C]}$$
를 균일 적용하고, 초기조건은 $T(\mathbf{x}, 0)=20$°C로 설정하였다. 24³ 격자에서 명시적 Euler FDM(dt=0.354s, 1693 step)으로 t=600s까지 풀이하였으며, 8개 시간 스냅샷(0.7, 5, 15, 30, 60, 120, 300, 600 s)에서 각 1,500점 무작위 샘플링하여 N=12,000점의 데이터셋을 구축하였다. 변위는 자유 열팽창 근사($\alpha=1.2\times10^{-5}$ /K, 중심 고정)로 산출하였으며, 데이터는 학습 9,600점 / 검증 2,400점으로 분할하였다.

### 3.3 학습 방법

**아키텍처**: 입력 $(x,y,z,t)$에 시공간 분리 Fourier 인코딩($L_{space}=4$, $L_{time}=2$)을 적용하여 32차원 특징을 생성하고, 5-layer 공유 트렁크(hidden=128, tanh) → 4-layer 온도 브랜치(hidden=512), 3-layer 변위 브랜치(hidden=256) → 단일 선형 헤드를 통해 $T \in \mathbb{R}$, $\mathbf{u} \in \mathbb{R}^3$를 출력한다. 총 1,090,180 파라미터.

**손실 함수**: 4-항 결합 손실
$$L = w_d L_d + w_h L_h + w_e L_e + w_{IC} L_{IC}$$

| 항 | 정의 | 가중치 |
|:----|:----|:----:|
| 데이터 | $L_d = \|T-\hat T\|^2 + \|\mathbf{u}-\hat{\mathbf{u}}\|^2$ | $w_d=1$ |
| 과도 열전도 | $L_h = \|\partial T/\partial t - \kappa\nabla^2 T\|^2$ ($\kappa=10^{-4}$ m²/s) | $w_h=10^{-4}$ |
| 열탄성 평형 | $L_e = \|\nabla\cdot\boldsymbol{\sigma}/\sigma_{ref}\|^2$, $\boldsymbol{\sigma}=\lambda(\text{tr}\varepsilon-3\alpha\Delta T)\mathbf{I}+2\mu(\varepsilon-\alpha\Delta T\mathbf{I})$ | $w_e=10^{-4}$ |
| 초기 조건 | $L_{IC}=\|T(\cdot,0)-T_{ref}\|^2$ | $w_{IC}=10^{-2}$ |

물리·IC 손실은 첫 100 epoch에 걸쳐 0→max로 점진 증가시킨다.

**적응 샘플링(RAR)**: 50 epoch마다 8,000점 후보에서 점별 PDE 잔차 $r_i=(\partial T_i/\partial t-\kappa\nabla^2T_i)^2$를 평가하고, 상위 512점을 collocation 풀에 누적 추가한다.

**최적화**: Adam(lr=$10^{-3}$, batch=2048) + CosineAnnealingWarmRestarts($T_0=150$, $T_{mult}=2$, $\eta_{min}=10^{-5}$) **500 epoch** 후 LBFGS(line_search=strong_wolfe, lr=0.5, history=100, tolerance=$10^{-12}$) **250 step** polishing.

**3-seed 앙상블**: seed [42, 123, 2024]로 동일 절차 학습 후, 검증점에서 3 모델의 예측 산술평균으로 최종 출력 산출. 단일 모델 대비 분산을 줄여 정확도·안정성을 동시 개선.

## 4. 연구결과

### 4.1 PINN 학습 성능 (3-seed 앙상블)

**Table 1. ISO 834 정육면체 학습 검증 성능**

| 구성 | $T$ NMAE | $u$ NMAE | combined |
|:----|:----:|:----:|:----:|
| 단일 seed 42 | 0.128% | 0.057% | 0.0922% |
| 단일 seed 123 | 0.129% | 0.054% | 0.0919% |
| 단일 seed 2024 | 0.125% | 0.056% | 0.0904% |
| **단일 시드 평균 ± std** | **0.128%** | **0.056%** | **0.0915 ± 0.0008%** (CV 0.87%) |
| **🏆 3-seed 앙상블 (예측 평균)** | **0.0792%** | **0.0333%** | **0.0562%** |

3개 시드의 단일 결과 변동계수(CV) 0.87%로 매우 높은 재현성을 확보하였으며, 3 모델의 예측 평균을 취한 앙상블이 단일 시드 평균 대비 **추가 38% 개선**(0.0915% → 0.0562%)을 달성하였다. 학습 중 물리 손실은 모두 작은 값에 수렴하여 모델이 단순 데이터 회귀가 아닌 PDE·IC를 만족하는 물리 일관 surrogate임을 확인하였다 (Figure 2(a), 2(b)). 시간 진화 시각화(Figure 3)에서 표면 온도가 ISO 834 곡선을 정확히 따르며(t=15s 184°C, 60s 349°C, 300s 576°C, 600s 678°C), 내부의 경계층 침투 거동과 자유 열팽창 변위(t=600s에서 최대 약 2.81 mm)가 정량적으로 재현됨을 확인하였다.

### 4.2 FDM 대비 비교 — 데이터 효용성

학습된 PINN 앙상블 모델을 동일 시나리오의 FDM 풀이와 정량 비교하였다.

**Table 2. PINN 앙상블 vs FDM 비교 (단일 ISO 834 시나리오, t∈[0, 600s])**

| 비교 항목 | FDM (24³ 격자) | PINN (학습 후 추론) |
|:----|:----:|:----:|
| 풀이 / 추론 시간 | 130 ms (전체 시공간 1회 풀이) | **2.6 ms (N=1,000)** / 10.7 ms (N=10,000) |
| 가속비 | 1× (기준) | **49× (N=1k)**, 12× (N=10k) |
| 임의 시점 t 직접 평가 | 시간 적분 처음부터 재실행 | **즉시** (forward pass) |
| 임의 위치 (x,y,z) 평가 | 격자 보간 오차 누적 | **격자 무관** 정확 평가 |
| 자동미분 (응력·민감도) | 추가 finite difference 계산 | **즉시** 사용 가능 |
| 매개변수 변경 적응 | 전체 재해석 | 재학습 필요 (한계) |
| FDM ground truth 대비 정확도 | (기준) | T MAE 1~3°C, NMAE ~1.4% |

PINN 앙상블은 단일 forward pass로 임의 N개 점에 대한 시공간 평가를 수행하며, N=1,000 query 시 FDM 대비 49배, N=10,000에서도 12배 빠르다. 자동미분을 통한 응력·민감도·열변형 미분량 산출이 즉시 가능하여, 임계 온도 도달 시간($t^*$ 산출, 예: 철근 위치가 538°C에 도달하는 시점) 같은 미분 의존 후속 응용에 즉시 활용 가능하다.

## 5. 결론

본 연구는 ISO 834 화재 노출 정육면체의 시공간 열-기계 연성 거동을 예측하는 4D PINN surrogate 프레임워크를 제안하였다. 시공간 분리 Fourier 인코딩, 분리 브랜치 출력, 4-항 결합 손실, RAR 적응 샘플링, Adam→LBFGS 2단계 최적화 + 3-seed 앙상블의 통합 학습으로 **결합 NMAE 0.0562%** (T 0.079%, u 0.033%)를 달성하였으며, 시드 간 변동계수(CV) 0.87%로 매우 높은 재현성을 확보하였다. 동일 시나리오의 FDM 풀이 대비 추론 속도가 N=1,000 query 시 49배 빠른 surrogate를 구축하였으며, 자동미분 기반 미분량 즉시 산출과 ISO 834 표준 부합으로 화재 공학의 내화 등급 평가·임계 시점 산출 등 실무에 직접 활용 가능하다. 향후 과제로는 (i) 다양한 형상·물성 매개변수 일반화 PINN, (ii) ASTM E119·HC 등 다른 화재 표준으로의 확장, (iii) 실험 측정 데이터에 대한 적용성 검증이 남아 있다.

---

**References** (선별)

[1] Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686-707.
[2] Tancik, M. et al. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. *NeurIPS*.
[3] Kendall, A., Gal, Y., Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and semantics. *CVPR*.
[4] Chen, Z., Badrinarayanan, V., Lee, C., Rabinovich, A. (2018). GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks. *ICML*.
[5] Wang, S., Yu, X., Perdikaris, P. (2022). When and why PINNs fail to train: A neural tangent kernel perspective. *Journal of Computational Physics*, 449, 110768.
[6] Lu, L., Meng, X., Mao, Z., Karniadakis, G. E. (2021). DeepXDE: A deep learning library for solving differential equations. *SIAM Review*, 63(1), 208-228.
[7] Wu, C., Zhu, M., Tan, Q., Kartha, Y., Lu, L. (2023). A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs. *Computer Methods in Applied Mechanics and Engineering*, 403, 115671.
[8] ISO 834-1:1999. *Fire-resistance tests — Elements of building construction — Part 1: General requirements*.
