import sys
sys.path.append('.')
from meshgraphnets_torch.dataset_torch import get_dataloader

print('=== 데이터 필드 구조 분석 ===')
try:
    loader = get_dataloader('data/deforming_plate', 'train', batch_size=1, fields=['world_pos', 'cells', 'node_type', 'mesh_pos'])
    batch = next(iter(loader))
    print('배치 키들:', list(batch.keys()))
    for key, tensor in batch.items():
        if hasattr(tensor, 'shape'):
            print(f'{key}: shape={tensor.shape}, dtype={tensor.dtype}')
        else:
            print(f'{key}: {type(tensor)}')
    
    # world_pos 상세 분석
    if 'world_pos' in batch:
        wp = batch['world_pos']
        print(f'\nworld_pos 상세:')
        print(f'  - 전체 shape: {wp.shape}')
        print(f'  - 시간 스텝 수: {wp.shape[1]}')
        print(f'  - 노드 수: {wp.shape[2]}') 
        print(f'  - 좌표 차원: {wp.shape[3]} (X, Y, Z)')
        print(f'  - 샘플 값 범위: min={wp.min().item():.3f}, max={wp.max().item():.3f}')
    
    # target|world_pos 분석
    if 'target|world_pos' in batch:
        twp = batch['target|world_pos']
        print(f'\ntarget|world_pos 상세:')
        print(f'  - shape: {twp.shape}')
        print(f'  - 샘플 값 범위: min={twp.min().item():.3f}, max={twp.max().item():.3f}')

except Exception as e:
    print(f'에러: {e}')
    import traceback
    traceback.print_exc()