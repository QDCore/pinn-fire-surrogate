"""
Future-3: Transient heat equation (시간 차원 + 올바른 물리 손실)
data/thermal_deformation/collocation_transient.pt 사용 (4D: x,y,z,t).

PDE 잔차:
  dT/dt - κ * ∇²T = 0    (1D heat eq with x-dependent BC 문제, 해석해 존재)
  κ = params.kappa = 1e-4

구성:
  - 데이터 손실: IC + BC (fitting)
  - 물리 손실: interior collocation point에서 transient heat residual
  - 평가: validation_transient.pt (해석해 기반 ground truth)
"""

import sys
sys.path.insert(0, '01_core_models')

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")
torch.manual_seed(123); np.random.seed(123)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

out = Path("04_outputs/v3_fire_scenario/future3_transient_seed123")
out.mkdir(parents=True, exist_ok=True)
print("\n" + "="*60); print("Future-3: Transient heat eq (시간 차원)"); print("="*60)

coll = torch.load("data/thermal_deformation/collocation_transient.pt", weights_only=False)
valid = torch.load("data/thermal_deformation/validation_transient.pt", weights_only=False)
params = torch.load("data/thermal_deformation/params_transient.pt", weights_only=False)
KAPPA = float(params['kappa'])
ALPHA = float(params['alpha'])
T_REF = float(params['T_ref'])
print(f"params: κ={KAPPA:.2e}, α={ALPHA:.2e}, T_ref={T_REF}, t_max={params['t_max']}")

# 데이터 텐서 준비
interior = coll['interior'].to(device)                   # (N_int, 4)
bc_h_c = coll['bc_hot_coords'].to(device);  bc_h_T = coll['bc_hot_T'].to(device);  bc_h_u = coll['bc_hot_uvw'].to(device)
bc_c_c = coll['bc_cold_coords'].to(device); bc_c_T = coll['bc_cold_T'].to(device); bc_c_u = coll['bc_cold_uvw'].to(device)
ic_c  = coll['ic_coords'].to(device);       ic_T = coll['ic_T'].to(device);       ic_u = coll['ic_uvw'].to(device)
val_c = valid['coords_t'].to(device); val_T = valid['T_true'].to(device); val_u = valid['uvw_true'].to(device)
print(f"interior={interior.shape}, bc_hot={bc_h_c.shape}, bc_cold={bc_c_c.shape}, ic={ic_c.shape}, val={val_c.shape}")

# 정규화 통계 (IC+BC 기준, 데이터 스코프에서 산출)
ref_coords = torch.cat([bc_h_c, bc_c_c, ic_c, interior], dim=0).cpu().numpy()
ref_T = torch.cat([bc_h_T, bc_c_T, ic_T], dim=0).cpu().numpy()
ref_u = torch.cat([bc_h_u, bc_c_u, ic_u], dim=0).cpu().numpy()
c_m, c_s = ref_coords.mean(axis=0), ref_coords.std(axis=0) + 1e-12
T_m, T_s = ref_T.mean(),            ref_T.std() + 1e-12
u_m, u_s = ref_u.mean(axis=0),      ref_u.std(axis=0) + 1e-12
c_m_t = torch.as_tensor(c_m, dtype=torch.float32, device=device)
c_s_t = torch.as_tensor(c_s, dtype=torch.float32, device=device)
T_m_t = torch.tensor(float(T_m), device=device); T_s_t = torch.tensor(float(T_s), device=device)
u_m_t = torch.as_tensor(u_m, dtype=torch.float32, device=device)
u_s_t = torch.as_tensor(u_s, dtype=torch.float32, device=device)

def nrm_c(x): return (x - c_m_t) / c_s_t
def nrm_T(x): return (x - T_m_t) / T_s_t
def nrm_u(x): return (x - u_m_t) / u_s_t


class FourierFeatures4D(nn.Module):
    """4D 입력용 Fourier: 3D 공간은 L=6, 시간은 별도 L_t=4"""
    def __init__(self, L_xyz=6, L_t=4):
        super().__init__()
        f_xyz = 2.0 ** torch.arange(L_xyz) * np.pi
        f_t   = 2.0 ** torch.arange(L_t)   * np.pi
        self.register_buffer('f_xyz', f_xyz)
        self.register_buffer('f_t', f_t)
        self.output_dim = 4 + 3 * 2 * L_xyz + 1 * 2 * L_t
    def forward(self, xt):
        xyz = xt[:, :3]; t = xt[:, 3:4]
        enc = [xt]
        for f in self.f_xyz:
            enc.append(torch.sin(f * xyz)); enc.append(torch.cos(f * xyz))
        for f in self.f_t:
            enc.append(torch.sin(f * t)); enc.append(torch.cos(f * t))
        return torch.cat(enc, dim=-1)


def _mlp(in_d, h, n):
    layers = [nn.Linear(in_d, h), nn.Tanh()]
    for _ in range(n - 1):
        layers += [nn.Linear(h, h), nn.Tanh()]
    return nn.Sequential(*layers)


class TransientPINN(nn.Module):
    def __init__(self, hidden_dim=128, temp_h=512, disp_h=256):
        super().__init__()
        self.encoder = FourierFeatures4D(L_xyz=6, L_t=4)
        self.trunk = _mlp(self.encoder.output_dim, hidden_dim, 5)
        self.temp_branch = _mlp(hidden_dim, temp_h, 4)
        self.disp_branch = _mlp(hidden_dim, disp_h, 3)
        self.head_T = nn.Linear(temp_h, 1)
        self.head_u = nn.Linear(disp_h, 3)
    def forward(self, xt):
        h = self.trunk(self.encoder(xt))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


model = TransientPINN().to(device)
print(f"params={sum(p.numel() for p in model.parameters()):,}")


def heat_residual(xt_phys_req):
    """dT/dt - κ·∇²T (physical T, physical coords)"""
    T_norm, _ = model(nrm_c(xt_phys_req))
    T_phys = T_norm * T_s_t + T_m_t                                # (N,1) °C
    dT = torch.autograd.grad(T_phys, xt_phys_req,
                              grad_outputs=torch.ones_like(T_phys),
                              create_graph=True, retain_graph=True)[0]   # (N,4)
    dT_dt = dT[:, 3:4]
    lap = torch.zeros_like(T_phys)
    for i in range(3):
        dTi = dT[:, i:i+1]
        d2Ti = torch.autograd.grad(dTi, xt_phys_req,
                                    grad_outputs=torch.ones_like(dTi),
                                    create_graph=True, retain_graph=True)[0][:, i:i+1]
        lap = lap + d2Ti
    return dT_dt - KAPPA * lap


# 타겟 (normalized)
bc_h_T_n = nrm_T(bc_h_T); bc_c_T_n = nrm_T(bc_c_T); ic_T_n = nrm_T(ic_T)
bc_h_u_n = nrm_u(bc_h_u); bc_c_u_n = nrm_u(bc_c_u); ic_u_n = nrm_u(ic_u)

EPOCHS = 1500
W_PDE_MAX = 5e-4
W_PDE_WARMUP = 300
LBFGS_STEPS = 60

T_r = float((val_T.max() - val_T.min()).item())
u_r = float((val_u.max() - val_u.min()).item())
best_comb, best_T_n, best_u_n = float('inf'), float('inf'), float('inf')
log = []

def evaluate(ep, l, phase, w_pde=0):
    global best_comb, best_T_n, best_u_n
    model.eval()
    with torch.no_grad():
        T_vp, u_vp = model(nrm_c(val_c))
        T_vp_d = T_vp * T_s_t + T_m_t
        u_vp_d = u_vp * u_s_t + u_m_t
    T_nmae = float((torch.abs(T_vp_d - val_T)).mean().item() / T_r)
    u_nmae = float((torch.abs(u_vp_d - val_u)).mean().item() / u_r)
    comb = 0.5*T_nmae + 0.5*u_nmae
    if comb < best_comb:
        best_comb, best_T_n, best_u_n = comb, T_nmae, u_nmae
        torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'phase': phase,
                    'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb},
                   out / "best_model.pt")
    log.append({'epoch': ep, 'phase': phase, 'loss': l, 'w_pde': w_pde,
                'T_nmae': T_nmae, 'uvw_nmae': u_nmae, 'combined': comb})
    return T_nmae, u_nmae, comb


opt = optim.Adam(model.parameters(), lr=1e-3)
sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=300, T_mult=2, eta_min=1e-5)

print(f"\n[Adam] {EPOCHS} ep, PDE warmup 0→{W_PDE_MAX} @ {W_PDE_WARMUP}ep")
for epoch in range(EPOCHS):
    model.train(); opt.zero_grad()
    # 데이터 손실 (IC + BC)
    T_ic_p, u_ic_p = model(nrm_c(ic_c));   L_ic = torch.mean((T_ic_p - ic_T_n)**2) + torch.mean((u_ic_p - ic_u_n)**2)
    T_hb_p, u_hb_p = model(nrm_c(bc_h_c)); L_bh = torch.mean((T_hb_p - bc_h_T_n)**2) + torch.mean((u_hb_p - bc_h_u_n)**2)
    T_cb_p, u_cb_p = model(nrm_c(bc_c_c)); L_bc = torch.mean((T_cb_p - bc_c_T_n)**2) + torch.mean((u_cb_p - bc_c_u_n)**2)
    L_data = L_ic + L_bh + L_bc

    # PDE 손실 (interior collocation) — 실제 좌표 기준 residual
    w_pde = W_PDE_MAX * min(1.0, epoch / max(1, W_PDE_WARMUP))
    if w_pde > 0:
        xt_req = interior.clone().detach().requires_grad_(True)
        res = heat_residual(xt_req)
        L_pde = torch.mean(res**2)
    else:
        L_pde = torch.tensor(0.0, device=device)

    loss = L_data + w_pde * L_pde
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step(); sch.step()

    if epoch % 100 == 0 or epoch == EPOCHS - 1:
        T_n, u_n, c_ = evaluate(epoch, loss.item(), 'adam', w_pde)
        print(f"[Ep {epoch:4d}] L_data={L_data.item():.3e} L_pde={L_pde.item():.3e} "
              f"w_pde={w_pde:.0e} | T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}% "
              f"lr={sch.get_last_lr()[0]:.2e}")

# LBFGS polishing (data-only로 안정화)
print(f"\n[LBFGS] {LBFGS_STEPS} step (data-only)")
lbfgs = optim.LBFGS(model.parameters(), lr=0.3, max_iter=20, history_size=50,
                    tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')
def closure():
    lbfgs.zero_grad()
    T_ic_p, u_ic_p = model(nrm_c(ic_c))
    T_hb_p, u_hb_p = model(nrm_c(bc_h_c))
    T_cb_p, u_cb_p = model(nrm_c(bc_c_c))
    loss = (torch.mean((T_ic_p - ic_T_n)**2) + torch.mean((u_ic_p - ic_u_n)**2)
            + torch.mean((T_hb_p - bc_h_T_n)**2) + torch.mean((u_hb_p - bc_h_u_n)**2)
            + torch.mean((T_cb_p - bc_c_T_n)**2) + torch.mean((u_cb_p - bc_c_u_n)**2))
    loss.backward()
    return loss
for step in range(LBFGS_STEPS):
    loss = lbfgs.step(closure)
    if step % 10 == 0 or step == LBFGS_STEPS - 1:
        T_n, u_n, c_ = evaluate(EPOCHS + step, loss.item(), 'lbfgs')
        print(f"[LBFGS {step:3d}] loss={loss.item():.3e} | T={T_n*100:.2f}% u={u_n*100:.2f}% comb={c_*100:.2f}%")

pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
print(f"\n[Future-3 transient] BEST T={best_T_n*100:.2f}% u={best_u_n*100:.2f}% comb={best_comb*100:.2f}%")
