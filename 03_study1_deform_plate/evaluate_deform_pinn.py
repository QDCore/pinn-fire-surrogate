"""
외력 기반 변형 예측 PINN 모델 평가 (Deforming Plate)
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# UTF-8 인코딩 설정
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '09_external_libs')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '01_core_models')))

from pinn_model import ElasticityPINN
from meshgraphnets_torch.dataset_torch import get_dataloader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def evaluate_checkpoint(checkpoint_path, model_config, data_path, batch_size=16):
    """체크포인트 평가"""
    
    # 모델 초기화
    model = ElasticityPINN(
        input_dim=model_config['input_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers']
    ).to(device)
    
    # 체크포인트 로드
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"  ✅ 모델 로드 성공")
    except Exception as e:
        print(f"  ❌ 모델 로드 실패: {e}")
        return None
    
    model.eval()
    
    # 테스트 데이터 로더
    try:
        test_loader = get_dataloader(
            path=data_path,
            split='test',
            batch_size=batch_size,
            fields=['world_pos', 'cells'],
            add_history=True,
            shuffle=False
        )
    except Exception as e:
        print(f"  ❌ 데이터 로더 생성 실패: {e}")
        return None
    
    # 평가
    total_mse = 0.0
    total_l2 = 0.0
    total_samples = 0
    all_errors = []
    
    mse_criterion = nn.MSELoss()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            try:
                inputs = batch['world_pos'].to(device)
                targets = batch['target|world_pos'].to(device)
                
                batch_size_actual = inputs.size(0)
                t = inputs.size(1) // 2
                
                current_input = inputs[:, t]
                current_target = targets[:, t]
                
                # 배치별 처리
                batch_predictions = []
                for b in range(batch_size_actual):
                    pred = model(current_input[b:b+1])
                    batch_predictions.append(pred)
                
                predictions = torch.cat(batch_predictions, dim=0)
                displacement_target = current_target - current_input
                
                # MSE
                mse = mse_criterion(predictions, displacement_target)
                total_mse += mse.item() * batch_size_actual
                
                # L2
                l2_error = torch.norm(predictions - displacement_target, p=2, dim=[1, 2])
                total_l2 += l2_error.sum().item()
                
                all_errors.extend(l2_error.cpu().numpy())
                total_samples += batch_size_actual
                
            except Exception as e:
                print(f"    배치 오류: {e}")
                continue
    
    if total_samples == 0:
        return None
    
    avg_mse = total_mse / total_samples
    avg_l2 = total_l2 / total_samples
    rmse = np.sqrt(avg_mse)
    
    all_errors = np.array(all_errors)
    max_error = np.max(all_errors) if len(all_errors) > 0 else 1.0
    nmae = np.mean(np.abs(all_errors)) / max_error * 100 if max_error > 0 else 0
    
    return {
        'mse': avg_mse,
        'rmse': rmse,
        'l2': avg_l2,
        'nmae': nmae,
        'max_error': max_error,
        'std_error': np.std(all_errors),
        'samples': total_samples
    }


def main():
    print("\n" + "=" * 80)
    print("🔬 외력 기반 변형 예측 PINN 모델 평가 (Deforming Plate)")
    print("=" * 80)
    
    # 체크포인트에 맞는 모델 설정 (hidden_dim=256, num_layers=8)
    model_config = {
        'input_dim': 3,
        'hidden_dim': 256,
        'num_layers': 8
    }
    
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data', 'deforming_plate'))
    
    checkpoint_dirs = [
        ('메인 체크포인트', os.path.join(os.path.dirname(__file__), '10_model_checkpoints', 'checkpoints')),
        ('백업 체크포인트', os.path.join(os.path.dirname(__file__), '10_model_checkpoints', 'checkpoints_backup_1113_0857'))
    ]
    
    all_results = []
    
    for dir_name, ckpt_dir in checkpoint_dirs:
        if not os.path.exists(ckpt_dir):
            print(f"\n⚠️  {dir_name} 디렉토리 없음: {ckpt_dir}")
            continue
        
        print(f"\n📁 {dir_name} 평가 중...")
        print("-" * 80)
        
        ckpt_files = sorted([f for f in os.listdir(ckpt_dir) if f.endswith('.pt')])
        
        # 최신 5개 평가
        for ckpt_file in ckpt_files[-5:]:
            ckpt_path = os.path.join(ckpt_dir, ckpt_file)
            epoch = int(ckpt_file.split('_')[-1].split('.')[0])
            
            print(f"\n  🔄 {ckpt_file} (에포크 {epoch})")
            
            results = evaluate_checkpoint(ckpt_path, model_config, data_path)
            
            if results:
                print(f"     MSE:       {results['mse']:.6f}")
                print(f"     RMSE:      {results['rmse']:.6f}")
                print(f"     L2 Error:  {results['l2']:.6f}")
                print(f"     NMAE:      {results['nmae']:.2f}%")
                print(f"     Max Error: {results['max_error']:.6f}")
                
                all_results.append({
                    'checkpoint': ckpt_file,
                    'epoch': epoch,
                    'directory': dir_name,
                    **results
                })
    
    # 최고 성능 결과
    if all_results:
        print("\n" + "=" * 80)
        print("🏆 최고 성능 결과 요약")
        print("=" * 80)
        
        best_rmse = min(all_results, key=lambda x: x['rmse'])
        
        print(f"\n✅ 최고 성능 모델:")
        print(f"   {best_rmse['checkpoint']} ({best_rmse['directory']})")
        print(f"   에포크: {best_rmse['epoch']}")
        print(f"\n📊 성능 지표:")
        print(f"   MSE:       {best_rmse['mse']:.6f}")
        print(f"   RMSE:      {best_rmse['rmse']:.6f}")
        print(f"   L2 Error:  {best_rmse['l2']:.6f}")
        print(f"   NMAE:      {best_rmse['nmae']:.2f}%")
        print(f"   Max Error: {best_rmse['max_error']:.6f}")
        print(f"   Std Dev:   {best_rmse['std_error']:.6f}")
        print(f"   샘플 수:   {best_rmse['samples']}")
        
        # 비교 테이블
        print(f"\n📋 전체 평가 결과:")
        print("-" * 80)
        print(f"{'에포크':<8} {'디렉토리':<20} {'RMSE':<12} {'MSE':<12} {'NMAE (%)':<12}")
        print("-" * 80)
        for r in sorted(all_results, key=lambda x: x['epoch']):
            print(f"{r['epoch']:<8} {r['directory']:<20} "
                  f"{r['rmse']:<12.6f} {r['mse']:<12.6f} {r['nmae']:<12.2f}")
        print("-" * 80)


if __name__ == '__main__':
    main()
