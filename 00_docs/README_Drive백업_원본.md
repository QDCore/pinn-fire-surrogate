# PINN Deforming Plate Project

## 📁 프로젝트 구조

```
defor_Current_Task/
├── 📂 defor_project/              ← 메인 PINN 프로젝트
│   ├── 01_core_models/           # PINN 모델 정의 및 학습 스크립트
│   ├── 02_simulators/            # 시뮬레이터 (basic, 3d, realtime, comparison)
│   ├── 03_animations/            # 애니메이션 생성 도구
│   ├── 04_outputs/               # 프로젝트 출력 결과물
│   ├── 05_tests/                 # 테스트 스크립트
│   ├── 06_documentation/         # 프로젝트 문서
│   ├── 07_scripts/               # 실행 스크립트
│   ├── 10_model_checkpoints/     # 학습된 모델
│   └── data/deforming_plate/     # 데이터셋 (✓ 정리 완료)
│       ├── meta.json             # 메타데이터
│       ├── train.tfrecord        # 학습 데이터 (9.4GB)
│       ├── valid.tfrecord        # 검증 데이터 (756MB)
│       └── test.tfrecord         # 테스트 데이터 (768MB)
│
├── 📂 visualizations/             # 시각화 결과물 (PNG, GIF, HTML)
├── 📂 visualization_scripts/      # 시각화 스크립트 (Python)
├── 📂 paper_documents/            # 논문 관련 문서 (MD, TEX)
├── 📂 figures/                    # 추가 그림 파일
└── 📂 04_outputs/                 # 공통 출력 폴더

```

## 🎯 주요 기능

- **PINN 모델**: Physics-Informed Neural Network를 이용한 판 변형 예측
- **데이터셋**: MeshGraphNets deforming_plate 데이터셋 (DeepMind Research)
- **시뮬레이터**: 실시간/3D 시뮬레이션 도구
- **시각화**: 학습 결과 및 예측 시각화

## 🚀 빠른 시작

### 1. 데이터셋 확인
```bash
cd defor_project/data/deforming_plate
python ../../validate_dataset.py
```

### 2. 모델 학습
```bash
cd defor_project
python 01_core_models/train_pinn_deform.py
```

### 3. 시뮬레이터 실행
```bash
streamlit run 02_simulators/basic_simulators/pinn_simulator.py
```

## 📊 데이터셋 정보

- **출처**: [DeepMind Research - MeshGraphNets](https://github.com/deepmind/deepmind-research/tree/master/meshgraphnets)
- **총 크기**: ~10.9 GB
- **레코드 수**: 
  - Train: 1000개 시퀀스
  - Valid: 100개 시퀀스
  - Test: 100개 시퀀스

## 📝 정리 내역 (2025-12-30)

### 변경 사항
1. ✅ 폴더명 변경: `defor - 복사본` → `defor_project`
2. ✅ 루트 파일 정리: 시각화/문서 파일을 카테고리별 폴더로 이동
3. ✅ 데이터 파일 정리: 중복 및 백업 파일 삭제
4. ✅ 프로젝트 구조 문서화

### 삭제된 파일
- `train-002 (1).tfrecord` (중복)
- `train.tfrecord.backup` (불완전한 백업)
- `valid.tfrecord.backup` (사용됨)
- `meta.json.backup` (불필요)

## 📖 추가 문서

자세한 설치 및 사용 방법은 다음 문서를 참고하세요:
- [defor_project/INSTALL.md](defor_project/INSTALL.md) - 설치 가이드
- [defor_project/README_STRUCTURE.md](defor_project/README_STRUCTURE.md) - 상세 폴더 구조

## 🔗 관련 링크

- DeepMind Research: https://github.com/deepmind/deepmind-research
- MeshGraphNets Paper: https://arxiv.org/abs/2010.03409
