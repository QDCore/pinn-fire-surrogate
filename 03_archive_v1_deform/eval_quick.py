# -*- coding: utf-8 -*-
import os, sys, torch, torch.nn as nn, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '09_external_libs'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '01_core_models'))

from pinn_model import ElasticityPINN
from meshgraphnets_torch.dataset_torch import get_dataloader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def eval_ckpt(ckpt_path, model_config, data_path):
    model = ElasticityPINN(**model_config).to(device)
    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
    except:
        return None
    
    model.eval()
    try:
        test_loader = get_dataloader(path=data_path, split='test', batch_size=16,
            fields=['world_pos', 'cells'], add_history=True, shuffle=False)
    except:
        return None
    
    total_mse, total_l2, total_samples = 0, 0, 0
    all_errors = []
    mse_criterion = nn.MSELoss()
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch['world_pos'].to(device)
            targets = batch['target|world_pos'].to(device)
            bs, t_max = inputs.size(0), inputs.size(1)
            t = t_max // 2
            curr_in = inputs[:, t]
            curr_tgt = targets[:, t]
            
            preds = []
            for b in range(bs):
                preds.append(model(curr_in[b:b+1]))
            preds = torch.cat(preds, dim=0)
            disp_tgt = curr_tgt - curr_in
            
            mse = mse_criterion(preds, disp_tgt)
            total_mse += mse.item() * bs
            
            l2_err = torch.norm(preds - disp_tgt, p=2, dim=[1, 2])
            total_l2 += l2_err.sum().item()
            all_errors.extend(l2_err.cpu().numpy())
            total_samples += bs
    
    if total_samples == 0: return None
    
    all_errors = np.array(all_errors)
    return {
        'mse': total_mse / total_samples,
        'rmse': np.sqrt(total_mse / total_samples),
        'l2': total_l2 / total_samples,
        'nmae': np.mean(np.abs(all_errors)) / (np.max(all_errors) + 1e-8) * 100,
        'samples': total_samples
    }

model_config = {'input_dim': 3, 'hidden_dim': 256, 'num_layers': 8}
data_path = os.path.join(os.path.dirname(__file__), 'data', 'deforming_plate')

print("[TEST] Deforming Plate PINN Evaluation")
print("=" * 70)

results = []
dirs = [
    ('Main', os.path.join(os.path.dirname(__file__), '10_model_checkpoints', 'checkpoints')),
    ('Backup', os.path.join(os.path.dirname(__file__), '10_model_checkpoints', 'checkpoints_backup_1113_0857'))
]

for dname, dpath in dirs:
    if not os.path.exists(dpath): continue
    print("\n[%s Checkpoints]" % dname)
    ckpts = sorted([f for f in os.listdir(dpath) if f.endswith('.pt')])[-5:]
    
    for cf in ckpts:
        epoch = int(cf.split('_')[-1].split('.')[0])
        res = eval_ckpt(os.path.join(dpath, cf), model_config, data_path)
        if res:
            print("  Ep %2d: RMSE=%.6f, MSE=%.6f, NMAE=%.2f%%" % (epoch, res['rmse'], res['mse'], res['nmae']))
            results.append({'epoch': epoch, 'dir': dname, **res})

if results:
    best = min(results, key=lambda x: x['rmse'])
    print("\n" + "=" * 70)
    print("[BEST] Epoch %d (%s)" % (best['epoch'], best['dir']))
    print("  RMSE: %.6f" % best['rmse'])
    print("  MSE:  %.6f" % best['mse'])
    print("  L2:   %.6f" % best['l2'])
    print("  NMAE: %.2f%%" % best['nmae'])
