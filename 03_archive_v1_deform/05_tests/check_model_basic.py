"""
체크포인트 파일 기본 분석 (PyTorch 없이)
"""

import os
from pathlib import Path
from datetime import datetime
import hashlib

def analyze_checkpoint_files():
    """체크포인트 파일들의 기본 분석"""
    checkpoint_dir = Path("checkpoints")
    
    if not checkpoint_dir.exists():
        print("❌ checkpoints 디렉토리가 존재하지 않습니다.")
        return False
    
    checkpoint_files = sorted(list(checkpoint_dir.glob("*.pt")))
    if not checkpoint_files:
        print("❌ 체크포인트 파일이 없습니다.")
        return False
    
    print(f"📁 발견된 체크포인트 파일: {len(checkpoint_files)}개")
    print("\n📊 체크포인트 파일 분석:")
    
    file_sizes = []
    file_hashes = []
    
    for i, checkpoint_file in enumerate(checkpoint_files):
        stat = checkpoint_file.stat()
        size_kb = stat.st_size / 1024
        mod_time = datetime.fromtimestamp(stat.st_mtime)
        
        # 파일 해시 계산 (첫 1KB만)
        with open(checkpoint_file, 'rb') as f:
            first_kb = f.read(1024)
            file_hash = hashlib.md5(first_kb).hexdigest()[:8]
        
        file_sizes.append(size_kb)
        file_hashes.append(file_hash)
        
        print(f"  {i+1:2d}. {checkpoint_file.name}")
        print(f"      크기: {size_kb:.1f} KB")
        print(f"      수정: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"      해시: {file_hash}")
        print()
    
    # 파일 크기 분석
    print("🔍 파일 크기 분석:")
    min_size = min(file_sizes)
    max_size = max(file_sizes)
    avg_size = sum(file_sizes) / len(file_sizes)
    
    print(f"  최소 크기: {min_size:.1f} KB")
    print(f"  최대 크기: {max_size:.1f} KB")
    print(f"  평균 크기: {avg_size:.1f} KB")
    print(f"  크기 차이: {max_size - min_size:.1f} KB")
    
    # 파일 크기가 모두 같은지 확인
    if max_size - min_size < 1:  # 1KB 이내 차이
        print("  ⚠️ 모든 파일이 거의 같은 크기입니다. 학습이 진행되지 않았을 수 있습니다.")
        size_issue = True
    else:
        print("  ✅ 파일 크기에 변화가 있습니다.")
        size_issue = False
    
    # 해시 중복 확인
    print("\n🔒 파일 내용 분석:")
    unique_hashes = set(file_hashes)
    if len(unique_hashes) == 1:
        print("  ⚠️ 모든 파일의 해시가 동일합니다. 내용이 변경되지 않았을 수 있습니다.")
        hash_issue = True
    elif len(unique_hashes) < len(file_hashes) * 0.8:
        print(f"  ⚠️ 중복된 해시가 많습니다. ({len(unique_hashes)}/{len(file_hashes)} 고유)")
        hash_issue = True
    else:
        print(f"  ✅ 파일 내용이 다양합니다. ({len(unique_hashes)}/{len(file_hashes)} 고유)")
        hash_issue = False
    
    # 시간순 정렬 확인
    print("\n⏰ 시간순 분석:")
    mod_times = [f.stat().st_mtime for f in checkpoint_files]
    is_chronological = all(mod_times[i] <= mod_times[i+1] for i in range(len(mod_times)-1))
    
    if is_chronological:
        print("  ✅ 파일들이 시간순으로 생성되었습니다.")
        time_issue = False
    else:
        print("  ⚠️ 파일 생성 시간이 순서대로가 아닙니다.")
        time_issue = True
    
    # 최근 파일 확인
    latest_file = max(checkpoint_files, key=lambda x: x.stat().st_mtime)
    latest_time = datetime.fromtimestamp(latest_file.stat().st_mtime)
    time_diff = datetime.now() - latest_time
    
    print(f"  📅 최신 파일: {latest_file.name}")
    print(f"  🕐 마지막 업데이트: {latest_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  ⏳ 경과 시간: {time_diff.days}일 {time_diff.seconds//3600}시간 전")
    
    return not (size_issue or hash_issue or time_issue)

def check_training_logs():
    """훈련 로그 파일 확인"""
    print("\n📝 훈련 로그 확인:")
    
    # 가능한 로그 파일들 확인
    log_patterns = ["*.log", "training_*.txt", "*.out", "nohup.out"]
    log_files = []
    
    for pattern in log_patterns:
        log_files.extend(Path(".").glob(pattern))
    
    if not log_files:
        print("  ⚠️ 훈련 로그 파일을 찾을 수 없습니다.")
        return False
    
    print(f"  📄 발견된 로그 파일: {len(log_files)}개")
    
    for log_file in log_files:
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'epoch' in content.lower() or 'loss' in content.lower():
                    print(f"    ✅ {log_file.name}: 훈련 관련 내용 포함")
                else:
                    print(f"    ❓ {log_file.name}: 훈련 관련 내용 미확인")
        except Exception as e:
            print(f"    ❌ {log_file.name}: 읽기 실패 ({e})")
    
    return True

def check_training_scripts():
    """훈련 스크립트 확인"""
    print("\n🔧 훈련 스크립트 확인:")
    
    training_scripts = ["train_*.py", "*train*.py"]
    script_files = []
    
    for pattern in training_scripts:
        script_files.extend(Path(".").glob(pattern))
    
    if not script_files:
        print("  ⚠️ 훈련 스크립트를 찾을 수 없습니다.")
        return False
    
    print(f"  🐍 발견된 스크립트: {len(script_files)}개")
    
    for script_file in script_files:
        stat = script_file.stat()
        mod_time = datetime.fromtimestamp(stat.st_mtime)
        size_kb = stat.st_size / 1024
        
        print(f"    📄 {script_file.name}: {size_kb:.1f}KB, 수정: {mod_time.strftime('%m-%d %H:%M')}")
        
        # 스크립트 내용 간단 분석
        try:
            with open(script_file, 'r', encoding='utf-8') as f:
                content = f.read()
                
                # 주요 키워드 확인
                keywords = {
                    'torch.save': content.count('torch.save'),
                    'checkpoint': content.count('checkpoint'),
                    'epoch': content.count('epoch'),
                    'loss': content.count('loss'),
                    'optimizer': content.count('optimizer')
                }
                
                keyword_info = ", ".join([f"{k}:{v}" for k, v in keywords.items() if v > 0])
                if keyword_info:
                    print(f"      🔍 키워드: {keyword_info}")
                
        except Exception as e:
            print(f"      ❌ 분석 실패: {e}")
    
    return True

def analyze_ground_truth_simulator():
    """Ground Truth 시뮬레이터의 모델 로딩 부분 분석"""
    print("\n🎯 Ground Truth 시뮬레이터 분석:")
    
    simulator_file = Path("ground_truth_vs_prediction_simulator.py")
    if not simulator_file.exists():
        print("  ❌ ground_truth_vs_prediction_simulator.py 파일을 찾을 수 없습니다.")
        return False
    
    try:
        with open(simulator_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 모델 로딩 관련 코드 확인
        if 'checkpoint_path' in content:
            print("  ✅ 체크포인트 경로 설정 확인됨")
        
        if 'torch.load' in content:
            print("  ✅ 모델 로딩 코드 확인됨")
        
        if 'load_state_dict' in content:
            print("  ✅ 상태 딕셔너리 로딩 코드 확인됨")
        
        # 하드코딩된 경로 확인
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if 'checkpoint_path' in line and '=' in line:
                print(f"  📍 라인 {i+1}: {line.strip()}")
        
        # 모델 정의 확인
        if 'class ElasticityPINN' in content:
            print("  ✅ PINN 모델 클래스 정의 확인됨")
        
        # 예측 함수 확인
        if 'def predict' in content or 'model(' in content:
            print("  ✅ 모델 예측 코드 확인됨")
        
        return True
        
    except Exception as e:
        print(f"  ❌ 파일 분석 실패: {e}")
        return False

def main():
    """메인 분석 함수"""
    print("🔍 PINN 모델 학습 결과 분석 (기본 버전)")
    print("=" * 60)
    
    # 1. 체크포인트 파일 분석
    checkpoint_ok = analyze_checkpoint_files()
    
    # 2. 훈련 로그 확인
    log_ok = check_training_logs()
    
    # 3. 훈련 스크립트 확인
    script_ok = check_training_scripts()
    
    # 4. 시뮬레이터 분석
    simulator_ok = analyze_ground_truth_simulator()
    
    # 최종 결과
    print("\n" + "=" * 60)
    print("📋 분석 결과 요약:")
    print(f"  📁 체크포인트 파일: {'정상' if checkpoint_ok else '문제 있음'}")
    print(f"  📝 훈련 로그: {'확인됨' if log_ok else '없음'}")
    print(f"  🔧 훈련 스크립트: {'확인됨' if script_ok else '없음'}")
    print(f"  🎯 시뮬레이터: {'정상' if simulator_ok else '문제 있음'}")
    
    print("\n🔍 문제 진단:")
    if not checkpoint_ok:
        print("  ⚠️ 체크포인트 파일에 문제가 있습니다:")
        print("     - 파일 크기가 모두 동일하거나")
        print("     - 파일 내용이 변경되지 않았거나")
        print("     - 시간순으로 생성되지 않았습니다")
        print("  💡 해결방안: 모델을 다시 훈련시켜보세요")
    
    if simulator_ok:
        print("  ✅ 시뮬레이터는 정상적으로 구성되어 있습니다")
    
    print("\n📊 권장사항:")
    print("  1. 최신 체크포인트 파일이 올바른 경로에 있는지 확인")
    print("  2. 체크포인트 파일의 크기와 내용이 변화하는지 확인")
    print("  3. 필요시 모델을 재훈련")
    print("  4. PyTorch 환경에서 실제 모델 로딩 테스트 수행")

if __name__ == "__main__":
    main()