"""
체크포인트 실제 내용 비교 분석 (바이너리 레벨)
"""

import os
from pathlib import Path
import struct

def analyze_checkpoint_binary():
    """체크포인트 파일의 바이너리 내용 분석"""
    checkpoint_dir = Path("checkpoints")
    checkpoint_files = sorted(list(checkpoint_dir.glob("pinn_model_checkpoint_epoch_*.pt")))
    
    if len(checkpoint_files) < 2:
        print("❌ 비교할 체크포인트가 충분하지 않습니다.")
        return
    
    print(f"🔍 {len(checkpoint_files)}개 체크포인트 바이너리 분석")
    
    # 각 파일의 특정 위치에서 바이트 샘플링
    sample_positions = [1000, 5000, 10000, 50000, 100000]  # 바이트 위치
    
    file_samples = {}
    
    for checkpoint_file in checkpoint_files:
        samples = []
        try:
            with open(checkpoint_file, 'rb') as f:
                file_size = os.path.getsize(checkpoint_file)
                
                for pos in sample_positions:
                    if pos < file_size:
                        f.seek(pos)
                        sample = f.read(16)  # 16바이트 읽기
                        samples.append(sample.hex()[:16])  # 처음 8바이트만 hex로
                    else:
                        samples.append('N/A')
                
                file_samples[checkpoint_file.name] = samples
                
        except Exception as e:
            print(f"❌ {checkpoint_file.name} 읽기 실패: {e}")
    
    # 결과 출력
    print("\n📊 바이너리 샘플 비교:")
    print("파일명".ljust(35) + " | " + " | ".join([f"위치{pos}" for pos in sample_positions]))
    print("-" * 120)
    
    for filename, samples in file_samples.items():
        sample_str = " | ".join([s.ljust(8) for s in samples])
        print(f"{filename}".ljust(35) + " | " + sample_str)
    
    # 중복 샘플 확인
    print("\n🔍 중복 분석:")
    for i, pos in enumerate(sample_positions):
        pos_samples = [samples[i] for samples in file_samples.values() if i < len(samples)]
        unique_samples = set(pos_samples)
        
        if len(unique_samples) == 1:
            print(f"  위치 {pos}: ❌ 모든 파일이 동일한 값 '{list(unique_samples)[0]}'")
        elif len(unique_samples) < len(pos_samples) * 0.8:
            print(f"  위치 {pos}: ⚠️ 중복이 많음 ({len(unique_samples)}/{len(pos_samples)} 고유)")
        else:
            print(f"  위치 {pos}: ✅ 다양한 값 ({len(unique_samples)}/{len(pos_samples)} 고유)")

def analyze_model_architecture():
    """시뮬레이터의 모델 아키텍처 분석"""
    print("\n🏗️ 모델 아키텍처 분석:")
    
    # ground_truth_vs_prediction_simulator.py에서 모델 정의 찾기
    try:
        with open("ground_truth_vs_prediction_simulator.py", 'r', encoding='utf-8') as f:
            content = f.read()
        
        # ElasticityPINN 클래스 찾기
        lines = content.split('\n')
        in_class = False
        class_lines = []
        
        for line in lines:
            if 'class ElasticityPINN' in line:
                in_class = True
                class_lines.append(line)
            elif in_class:
                if line.strip() and not line.startswith(' ') and not line.startswith('\t'):
                    break
                class_lines.append(line)
        
        if class_lines:
            print("  ✅ PINN 모델 클래스 발견:")
            for line in class_lines[:20]:  # 처음 20줄만
                if line.strip():
                    print(f"    {line}")
            if len(class_lines) > 20:
                print(f"    ... (총 {len(class_lines)}줄)")
        else:
            print("  ❌ PINN 모델 클래스를 찾을 수 없습니다.")
    
    except Exception as e:
        print(f"  ❌ 모델 아키텍처 분석 실패: {e}")

def check_pytorch_pickle_format():
    """PyTorch 체크포인트의 pickle 형식 확인"""
    print("\n📦 PyTorch 체크포인트 형식 분석:")
    
    checkpoint_files = sorted(list(Path("checkpoints").glob("*.pt")))[:3]  # 처음 3개만
    
    for checkpoint_file in checkpoint_files:
        try:
            with open(checkpoint_file, 'rb') as f:
                # PyTorch 파일은 pickle 형식이므로 매직 넘버 확인
                magic = f.read(4)
                
                if magic == b'\\x80\\x03':  # pickle protocol 3
                    print(f"  ✅ {checkpoint_file.name}: 유효한 pickle 형식")
                elif magic.startswith(b'PK'):  # ZIP 형식 (PyTorch 1.6+)
                    print(f"  ✅ {checkpoint_file.name}: ZIP 기반 PyTorch 형식")
                else:
                    print(f"  ❓ {checkpoint_file.name}: 알 수 없는 형식 (매직: {magic.hex()})")
                
                # 파일 내 문자열 패턴 검색
                f.seek(0)
                content = f.read(10000)  # 처음 10KB만
                
                patterns = [b'model_state_dict', b'optimizer_state_dict', b'epoch', b'loss']
                found_patterns = []
                
                for pattern in patterns:
                    if pattern in content:
                        found_patterns.append(pattern.decode())
                
                if found_patterns:
                    print(f"    📋 발견된 키워드: {', '.join(found_patterns)}")
                else:
                    print(f"    ⚠️ 예상 키워드를 찾을 수 없습니다.")
                
        except Exception as e:
            print(f"  ❌ {checkpoint_file.name} 분석 실패: {e}")

def examine_training_progress():
    """훈련 진행 상황 추정"""
    print("\n📈 훈련 진행 상황 추정:")
    
    checkpoint_files = sorted(list(Path("checkpoints").glob("pinn_model_checkpoint_epoch_*.pt")))
    
    # 파일명에서 에포크 번호 추출
    epochs = []
    for f in checkpoint_files:
        try:
            epoch_num = int(f.stem.split('_')[-1])
            epochs.append(epoch_num)
        except:
            pass
    
    if epochs:
        print(f"  📊 에포크 범위: {min(epochs)} ~ {max(epochs)}")
        print(f"  📝 총 에포크 수: {len(epochs)}")
        
        # 연속성 확인
        expected_epochs = set(range(min(epochs), max(epochs) + 1))
        actual_epochs = set(epochs)
        missing_epochs = expected_epochs - actual_epochs
        
        if missing_epochs:
            print(f"  ⚠️ 누락된 에포크: {sorted(missing_epochs)}")
        else:
            print(f"  ✅ 모든 에포크가 연속적으로 저장됨")
        
        # 중복 확인
        duplicate_epochs = [e for e in epochs if epochs.count(e) > 1]
        if duplicate_epochs:
            print(f"  ⚠️ 중복된 에포크: {set(duplicate_epochs)}")
        else:
            print(f"  ✅ 중복된 에포크 없음")
    
    # 시간 간격 분석
    if len(checkpoint_files) >= 2:
        times = [f.stat().st_mtime for f in checkpoint_files]
        time_diffs = [times[i+1] - times[i] for i in range(len(times)-1)]
        
        avg_interval = sum(time_diffs) / len(time_diffs)
        print(f"  ⏱️ 평균 저장 간격: {avg_interval/60:.1f}분")
        
        if avg_interval < 60:  # 1분 미만
            print(f"  ⚠️ 저장 간격이 너무 짧습니다. 실제 훈련이 진행되지 않았을 수 있습니다.")
        elif avg_interval > 3600:  # 1시간 초과
            print(f"  ⚠️ 저장 간격이 너무 깁니다. 훈련이 매우 느리거나 문제가 있을 수 있습니다.")
        else:
            print(f"  ✅ 적절한 저장 간격입니다.")

def main():
    """메인 분석 함수"""
    print("🔍 PINN 체크포인트 심층 분석")
    print("=" * 60)
    
    # 1. 바이너리 내용 분석
    analyze_checkpoint_binary()
    
    # 2. 모델 아키텍처 분석
    analyze_model_architecture()
    
    # 3. PyTorch 형식 확인
    check_pytorch_pickle_format()
    
    # 4. 훈련 진행 상황 분석
    examine_training_progress()
    
    print("\n" + "=" * 60)
    print("📋 종합 진단:")
    print("1. 체크포인트 파일들이 존재하지만 크기가 거의 동일")
    print("2. 바이너리 내용 분석으로 실제 변화 여부 확인 필요")
    print("3. 시뮬레이터는 최신 체크포인트(epoch_16)를 로드하도록 설정됨")
    print("4. 모델 아키텍처는 정상적으로 정의되어 있음")
    
    print("\n💡 권장사항:")
    print("1. 실제 PyTorch 환경에서 체크포인트 로드 테스트")
    print("2. 훈련 스크립트 재실행으로 새로운 체크포인트 생성")
    print("3. 로그 파일 확인으로 훈련 진행 상황 파악")
    print("4. 모델 예측 결과와 Ground Truth 비교")

if __name__ == "__main__":
    main()