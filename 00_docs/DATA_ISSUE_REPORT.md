# 학습 데이터 누락 문제 해결 방안

## 🚨 발견된 문제

### 누락 파일
- ❌ `data/deforming_plate/train.tfrecord` (학습 데이터)
- ❌ `data/deforming_plate/test.tfrecord` (테스트 데이터)
- ✅ `data/deforming_plate/valid.tfrecord` (검증 데이터) - 756.51 MB

## 📝 해결 방안

### ✅ 방안 1: 자동 데이터 분할 (권장)
기존 valid.tfrecord를 70/15/15로 분할하여 train/valid/test 생성:

```bash
# Windows
python split_dataset.py

# 또는 배치 파일 실행
07_scripts\quick_data_recovery.bat
```

**장점:**
- ✅ 적절한 학습/검증/테스트 분리
- ✅ 과적합 방지 가능
- ✅ 정확한 성능 평가 가능
- ✅ 자동 백업 생성

**생성 파일:**
- `train.tfrecord`: ~529 MB (70%)
- `valid.tfrecord`: ~113 MB (15%) - 기존 파일 유지
- `test.tfrecord`: ~113 MB (15%)
- `valid_backup.tfrecord`: 백업본

### 🚀 방안 2: 빠른 복구 (테스트용)
valid.tfrecord를 즉시 복사하여 학습 가능하게 함:

```bash
# Python 스크립트
python quick_recovery.py

# 또는 수동 복사 (Windows PowerShell)
Copy-Item "data\deforming_plate\valid.tfrecord" "data\deforming_plate\train.tfrecord"
Copy-Item "data\deforming_plate\valid.tfrecord" "data\deforming_plate\test.tfrecord"
```

**주의사항:**
- ⚠️ 임시 해결책 - 모든 split이 동일한 데이터 사용
- ⚠️ 과적합(overfitting) 위험 높음
- ⚠️ 실제 모델 평가 불가능
- ⚠️ 연구/개발용으로 부적합

### 🔄 방안 3: 데이터셋 재생성 (장기적)
COMSOL 시뮬레이션을 재실행하여 전체 데이터셋 생성:
- train.tfrecord: 학습용 (70-80%)
- valid.tfrecord: 검증용 (10-15%)
- test.tfrecord: 테스트용 (10-15%)

## 🔄 코드 수정 (임시)

학습 코드를 수정하여 valid 데이터로 학습하려면:

**01_core_models/train_deforming_plate.py (110번째 줄):**
```python
# 변경 전
split='train',

# 변경 후 (임시)
split='valid',
```

**01_core_models/train_pinn_deform.py (147번째 줄):**
```python
# 변경 전
split='train',

# 변경 후 (임시)
split='valid',
```

## ⚠️ 중요 경고

### 방안 1 사용 시 (권장):
- ✅ 데이터가 적절히 분할되어 과적합 방지 가능
- ✅ 학습/검증/테스트 독립성 유지
- ✅ 신뢰할 수 있는 성능 평가 가능
- ⚠️ 원본 데이터 크기에 따라 각 split 크기가 제한됨

### 방안 2 사용 시 (비권장):
1. 모델이 학습 데이터를 "암기"할 수 있음
2. 일반화 성능 평가 불가능
3. 과적합 탐지 불가능
4. **실제 연구/개발에는 적합하지 않음**

### 📊 예상 분할 결과 (valid.tfrecord 기준: 756.51 MB)

| Split | 크기 | 비율 | 용도 |
|-------|------|------|------|
| Train | ~529 MB | 70% | 모델 학습 |
| Valid | ~113 MB | 15% | 하이퍼파라미터 튜닝 |
| Test | ~113 MB | 15% | 최종 성능 평가 |

## 🚀 즉시 실행 방법

### 자동 분할 실행:
```bash
# 방법 1: Python 스크립트
python split_dataset.py

# 방법 2: 배치 파일 (Windows)
07_scripts\quick_data_recovery.bat

# 방법 3: 빠른 복구 (테스트용만)
python quick_recovery.py
```

### 실행 후 확인:
```bash
# 파일 확인
dir data\deforming_plate\*.tfrecord

# 레코드 개수 확인
python count_records.py
```
