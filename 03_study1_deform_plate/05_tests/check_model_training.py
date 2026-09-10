"""
체크포인트 파일 검증 및 모델 학습 결과 확인 스크립트
"""

import torch
import os
from pathlib import Path
import numpy as np

def check_checkpoint_integrity():
    """체크포인트 파일의 무결성 검사"""
    checkpoint_dir = Path("checkpoints")
    
    if not checkpoint_dir.exists():
        print("❌ checkpoints 디렉토리가 존재하지 않습니다.")
        return False
    
    checkpoint_files = list(checkpoint_dir.glob("*.pt"))
    if not checkpoint_files:
        print("❌ 체크포인트 파일이 없습니다.")
        return False
    
    print(f"📁 발견된 체크포인트 파일: {len(checkpoint_files)}개")
    
    # 최신 체크포인트 검사
    latest_checkpoint = max(checkpoint_files, key=lambda x: x.stat().st_mtime)
    print(f"🔍 최신 체크포인트: {latest_checkpoint.name}")
    print(f"📅 생성 시간: {latest_checkpoint.stat().st_mtime}")
    print(f"💾 파일 크기: {latest_checkpoint.stat().st_size / 1024:.1f} KB")
    
    # 체크포인트 로드 테스트
    try:
        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
        print(f"✅ 체크포인트 로드 성공!")
        
        # 체크포인트 내용 분석
        if isinstance(checkpoint, dict):
            print(f"📊 체크포인트 키들: {list(checkpoint.keys())}")
            
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                print(f"🧠 모델 상태 키 개수: {len(state_dict.keys())}")
                
                # 모델 파라미터 분석
                total_params = 0
                for key, tensor in state_dict.items():
                    total_params += tensor.numel()
                    print(f"  📏 {key}: {tensor.shape}")
                
                print(f"🔢 총 파라미터 수: {total_params:,}")
                
                # 파라미터 값 범위 확인
                first_layer_weights = state_dict.get('layers.0.weight', None)
                if first_layer_weights is not None:
                    print(f"🎯 첫 번째 레이어 가중치 범위: [{first_layer_weights.min():.4f}, {first_layer_weights.max():.4f}]")
                    print(f"📈 첫 번째 레이어 가중치 평균: {first_layer_weights.mean():.4f}")
                    print(f"📊 첫 번째 레이어 가중치 표준편차: {first_layer_weights.std():.4f}")
                
                # 훈련 정보 확인
                if 'epoch' in checkpoint:
                    print(f"📈 에포크: {checkpoint['epoch']}")
                if 'loss' in checkpoint:
                    print(f"📉 손실값: {checkpoint['loss']:.6f}")
                if 'optimizer_state_dict' in checkpoint:
                    print(f"⚙️ 옵티마이저 상태 포함됨")
                
                return True
            else:
                print("⚠️ 'model_state_dict' 키가 없습니다.")
                print(f"📊 직접 상태 사전 키 개수: {len(checkpoint.keys())}")
                return True
        else:
            print("⚠️ 체크포인트가 딕셔너리 형태가 아닙니다.")
            return False
            
    except Exception as e:
        print(f"❌ 체크포인트 로드 실패: {e}")
        return False

def test_model_prediction():
    """모델 예측 테스트"""
    print("\n🧪 모델 예측 테스트")
    
    # 간단한 PINN 모델 정의 (원본과 동일한 구조)
    class ElasticityPINN(torch.nn.Module):
        def __init__(self, hidden_dim=256):
            super().__init__()
            layers = []
            input_dim = 3  # x, y, t
            
            # 입력층
            layers.append(torch.nn.Linear(input_dim, hidden_dim))
            layers.append(torch.nn.Tanh())
            
            # 은닉층들
            for _ in range(8):
                layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
                layers.append(torch.nn.Tanh())
            
            # 출력층
            layers.append(torch.nn.Linear(hidden_dim, 3))  # ux, uy, uz
            
            self.layers = torch.nn.Sequential(*layers)
        
        def forward(self, x, y, t):
            inputs = torch.stack([x, y, t], dim=-1)
            return self.layers(inputs)
    
    # 모델 로드
    try:
        checkpoint_path = "checkpoints/pinn_model_checkpoint_epoch_16.pt"
        if not Path(checkpoint_path).exists():
            checkpoint_files = list(Path("checkpoints").glob("*.pt"))
            if checkpoint_files:
                checkpoint_path = str(max(checkpoint_files, key=lambda x: x.stat().st_mtime))
            else:
                print("❌ 체크포인트 파일을 찾을 수 없습니다.")
                return False
        
        model = ElasticityPINN(hidden_dim=256)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        print(f"✅ 모델 로드 성공: {checkpoint_path}")
        
        # 테스트 데이터로 예측
        with torch.no_grad():
            # 테스트 포인트들
            x_test = torch.tensor([0.0, 0.5, 1.0])
            y_test = torch.tensor([0.0, 0.5, 1.0])
            t_test = torch.tensor([0.0, 0.5, 1.0])
            
            # 그리드 생성
            X, Y, T = torch.meshgrid(x_test, y_test, t_test, indexing='ij')
            X_flat = X.flatten()
            Y_flat = Y.flatten()
            T_flat = T.flatten()
            
            # 예측
            predictions = model(X_flat, Y_flat, T_flat)
            
            print(f"🎯 예측 결과 형태: {predictions.shape}")
            print(f"📊 예측값 범위:")
            print(f"  ux: [{predictions[:, 0].min():.6f}, {predictions[:, 0].max():.6f}]")
            print(f"  uy: [{predictions[:, 1].min():.6f}, {predictions[:, 1].max():.6f}]")
            print(f"  uz: [{predictions[:, 2].min():.6f}, {predictions[:, 2].max():.6f}]")
            
            # 특정 지점에서의 예측값
            center_pred = model(torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([1.0]))
            print(f"🎯 중심점(0.5, 0.5, t=1.0) 예측:")
            print(f"  ux: {center_pred[0, 0].item():.6f}")
            print(f"  uy: {center_pred[0, 1].item():.6f}")
            print(f"  uz: {center_pred[0, 2].item():.6f}")
            
            # 시간에 따른 변화 확인
            time_points = torch.linspace(0, 2, 11)
            x_center = torch.full_like(time_points, 0.5)
            y_center = torch.full_like(time_points, 0.5)
            
            time_predictions = model(x_center, y_center, time_points)
            
            print(f"\n⏰ 시간별 중심점 변위 (uz):")
            for i, (t, uz) in enumerate(zip(time_points, time_predictions[:, 2])):
                print(f"  t={t:.1f}: uz={uz:.6f}")
            
            # 예측값이 모두 0인지 확인 (학습되지 않은 모델의 징후)
            max_abs_pred = torch.max(torch.abs(predictions)).item()
            if max_abs_pred < 1e-10:
                print("⚠️ 경고: 예측값이 거의 0입니다. 모델이 제대로 학습되지 않았을 수 있습니다.")
                return False
            else:
                print(f"✅ 예측값 정상 범위: 최대 절댓값 {max_abs_pred:.6f}")
                return True
                
    except Exception as e:
        print(f"❌ 모델 예측 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

def compare_checkpoints():
    """여러 체크포인트 간 비교"""
    print("\n🔍 체크포인트 비교 분석")
    
    checkpoint_files = sorted(list(Path("checkpoints").glob("*.pt")))
    if len(checkpoint_files) < 2:
        print("⚠️ 비교할 체크포인트가 충분하지 않습니다.")
        return
    
    print(f"📁 비교할 체크포인트: {len(checkpoint_files)}개")
    
    # 첫 번째와 마지막 체크포인트 비교
    first_checkpoint = checkpoint_files[0]
    last_checkpoint = checkpoint_files[-1]
    
    try:
        first_data = torch.load(first_checkpoint, map_location='cpu')
        last_data = torch.load(last_checkpoint, map_location='cpu')
        
        # 상태 딕셔너리 추출
        if 'model_state_dict' in first_data:
            first_state = first_data['model_state_dict']
            last_state = last_data['model_state_dict']
        else:
            first_state = first_data
            last_state = last_data
        
        # 파라미터 변화 분석
        print(f"📊 파라미터 변화 분석:")
        total_change = 0
        param_count = 0
        
        for key in first_state.keys():
            if key in last_state:
                first_param = first_state[key]
                last_param = last_state[key]
                
                # 평균 절대 변화량
                change = torch.mean(torch.abs(last_param - first_param)).item()
                total_change += change
                param_count += 1
                
                print(f"  {key}: 평균 변화량 {change:.6f}")
        
        avg_change = total_change / param_count if param_count > 0 else 0
        print(f"🔄 전체 평균 파라미터 변화량: {avg_change:.6f}")
        
        if avg_change < 1e-10:
            print("⚠️ 경고: 파라미터 변화가 거의 없습니다. 학습이 제대로 진행되지 않았을 수 있습니다.")
        else:
            print("✅ 파라미터가 정상적으로 업데이트되었습니다.")
        
        # 손실값 비교 (있는 경우)
        if 'loss' in first_data and 'loss' in last_data:
            first_loss = first_data['loss']
            last_loss = last_data['loss']
            print(f"📉 손실값 변화: {first_loss:.6f} → {last_loss:.6f} (변화량: {last_loss - first_loss:.6f})")
        
    except Exception as e:
        print(f"❌ 체크포인트 비교 실패: {e}")

def main():
    """메인 검증 함수"""
    print("🔍 PINN 모델 학습 결과 검증 시작")
    print("=" * 50)
    
    # 1. 체크포인트 무결성 검사
    checkpoint_ok = check_checkpoint_integrity()
    
    if not checkpoint_ok:
        print("\n❌ 체크포인트 검사 실패")
        return
    
    # 2. 모델 예측 테스트
    prediction_ok = test_model_prediction()
    
    # 3. 체크포인트 비교
    compare_checkpoints()
    
    # 최종 결과
    print("\n" + "=" * 50)
    print("📋 최종 검증 결과:")
    print(f"  ✅ 체크포인트 로드: {'성공' if checkpoint_ok else '실패'}")
    print(f"  ✅ 모델 예측: {'성공' if prediction_ok else '실패'}")
    
    if checkpoint_ok and prediction_ok:
        print("\n🎉 모델이 정상적으로 학습되었고 예측이 가능합니다!")
    else:
        print("\n⚠️ 모델에 문제가 있을 수 있습니다. 재학습을 고려해보세요.")

if __name__ == "__main__":
    main()