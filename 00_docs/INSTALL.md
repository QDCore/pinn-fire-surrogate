# PINN Deforming Plate Project - 설치 가이드

## 🚀 빠른 시작

### 1. Python 환경 확인
```bash
python --version  # Python 3.8 이상 필요
```

### 2. 가상환경 생성 (권장)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. 의존성 패키지 설치
```bash
pip install -r requirements.txt
```

### 4. 커스텀 라이브러리 경로 설정
프로젝트는 커스텀 MeshGraphNets 구현을 사용합니다:
```bash
# Windows PowerShell
$env:PYTHONPATH = "$PWD\09_external_libs"

# Windows CMD
set PYTHONPATH=%CD%\09_external_libs

# Linux/Mac
export PYTHONPATH=$PWD/09_external_libs
```

또는 영구적으로 설정하려면 시스템 환경 변수에 추가하세요.

## 📦 주요 패키지 설명

| 패키지 | 용도 |
|--------|------|
| torch | 딥러닝 프레임워크 |
| numpy, scipy | 과학 계산 |
| matplotlib, plotly | 시각화 |
| streamlit | 웹 인터페이스 |
| opencv-python | 비디오/이미지 처리 |

## 🎮 실행 방법

### PINN 모델 학습
```bash
python 01_core_models/train_pinn_deform.py
```

### 시뮬레이터 실행
```bash
# Streamlit 기반 시뮬레이터
streamlit run 02_simulators/basic_simulators/pinn_simulator.py

# 또는 배치 스크립트 사용 (Windows)
07_scripts\run_simulator.bat
```

### 애니메이션 생성
```bash
python 03_animations/animation_creator.py
```

## 🖥️ GPU 지원

CUDA를 사용하려면 PyTorch GPU 버전을 설치하세요:
```bash
# CUDA 11.8 예시
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

GPU 사용 가능 여부 확인:
```bash
python 05_tests/check_gpu.py
```

## 📂 프로젝트 구조

```
defor/
├── 01_core_models/          # PINN 모델 정의 및 학습
├── 02_simulators/           # 시뮬레이터 (basic, 3d, realtime, comparison)
├── 03_animations/           # 애니메이션 생성 도구
├── 04_outputs/              # 결과 출력 (이미지, 비디오, 로그)
├── 05_tests/                # 테스트 스크립트
├── 06_documentation/        # 문서 및 논문
├── 07_scripts/              # 실행 스크립트
├── 09_external_libs/        # 외부 라이브러리
├── 10_model_checkpoints/    # 학습된 모델
└── data/                    # 데이터셋
```

## ⚠️ 문제 해결

### ImportError: No module named 'meshgraphnets_torch'
- PYTHONPATH 설정 확인
- `09_external_libs` 디렉토리 경로가 올바른지 확인

### CUDA out of memory
- 배치 크기 감소
- 더 작은 모델 사용
- CPU로 전환: `device = torch.device('cpu')`

### Streamlit 실행 오류
```bash
pip install --upgrade streamlit
```

## 📞 지원

- 프로젝트 구조: `README_STRUCTURE.md` 참조
- 문서: `06_documentation/` 폴더 확인
- 테스트: `05_tests/` 폴더의 스크립트 실행

## 📝 업데이트 로그

- **2025-12-29**: 통합 requirements.txt 생성, 설치 가이드 추가
- **2025-11-21**: 프로젝트 구조 완전 정리 (v3.0)
