"""후속연구 공통 모듈 - 화재 조건을 입력으로 받는 파라메트릭 4D PINN  [후속연구 W2]

선행 연구 3의 `02_prior_work/transient_common.py`에서 Fourier 인코딩, MLP 블록,
과도 열전도·열탄성 평형 잔차를 그대로 가져다 쓴다. 여기서 새로 정의하는 것은
  - CoupledPINN_4D_Param  : 입력에 화재 one-hot 4차원을 붙인 모델
  - fire_curve_torch      : 4종 화재 곡선의 torch 버전 (BC 손실용)
  - load_multifire_dataset: 화재별 층화 분할 + 공통 정규화
  - evaluate_param        : 화재별 / 시간 구간별 NMAE
뿐이다. 물리 잔차를 새로 쓰지 않은 이유는 D0 가 '선행 ABC + 화재 차원'이어야
결과 차이의 원인을 화재 조건 하나로 좁힐 수 있기 때문이다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_PRIOR = Path(__file__).resolve().parents[2] / "02_prior_work"
if str(_PRIOR) not in sys.path:
    sys.path.insert(0, str(_PRIOR))

from transient_common import (  # noqa: E402,F401  선행 물리·인코딩을 그대로 재사용
    KAPPA, T_REF, FourierFeatures4D, _mlp,
    equilibrium_residual_4d, heat_transient_residual,
    heat_transient_residual_per_point, sample_ic_coords,
)

FIRE_ORDER = ["iso834", "astm_e119", "hc", "rws"]
FIRE_LABEL = {"iso834": "ISO 834", "astm_e119": "ASTM E119", "hc": "HC", "rws": "RWS"}
N_FIRE = len(FIRE_ORDER)
L_DOMAIN = 0.5
T_MAX_S = 600.0

# 개요 3.4 평가 축 2 - 시간 구간 (lo, hi]
TIME_WINDOWS = {
    "early(0-60s)": (-1.0, 60.0),
    "mid(60-300s)": (60.0, 300.0),
    "late(300-600s)": (300.0, 600.0),
}


class CoupledPINN_4D_Param(nn.Module):
    """CoupledPINN_4D 에 화재 조건 one-hot 을 더한 모델.

    입력: Fourier(x,y,z,t) 32차원 + 화재 4차원 = 36차원 -> 공유 트렁크
    나머지(트렁크 5층 128, 온도 브랜치 4층 512, 변위 브랜치 3층 256)는 선행과 동일.
    화재 벡터는 좌표와 별도 인자로 받는다 - PDE 잔차의 미분이 (x,y,z,t)에만 걸리게 하기 위함.
    """

    def __init__(self, L_space=4, L_time=2, hidden_dim=128, temp_h=512, disp_h=256, n_fire=N_FIRE):
        super().__init__()
        self.encoder = FourierFeatures4D(L_space, L_time)
        self.trunk = _mlp(self.encoder.output_dim + n_fire, hidden_dim, 5)
        self.temp_branch = _mlp(hidden_dim, temp_h, 4)
        self.disp_branch = _mlp(hidden_dim, disp_h, 3)
        self.head_T = nn.Linear(temp_h, 1)
        self.head_u = nn.Linear(disp_h, 3)

    def forward(self, coords, fire):
        h = self.trunk(torch.cat([self.encoder(coords), fire], dim=-1))
        return self.head_T(self.temp_branch(h)), self.head_u(self.disp_branch(h))


# -- 화재 곡선 (generate_multifire_dataset.py 의 numpy 버전과 동일해야 함) --
_RWS_T_MIN = [0.0, 3.0, 5.0, 10.0, 30.0, 60.0, 90.0, 120.0]
_RWS_T_DEG = [20.0, 890.0, 1140.0, 1200.0, 1300.0, 1350.0, 1300.0, 1200.0]


def _interp_torch(x, xp, fp):
    """np.interp 와 같은 1차 선형 보간 (xp 오름차순, 범위 밖은 끝값)"""
    xp = torch.as_tensor(xp, dtype=x.dtype, device=x.device)
    fp = torch.as_tensor(fp, dtype=x.dtype, device=x.device)
    idx = torch.clamp(torch.searchsorted(xp, x.contiguous(), right=True) - 1, 0, len(xp) - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    w = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0)
    return fp[idx] + w * (fp[idx + 1] - fp[idx])


def fire_curve_torch(t_sec, fire_id):
    """화재별 표면 온도 [C]. t_sec, fire_id 는 같은 길이의 1D 텐서."""
    t_m = t_sec / 60.0
    t_h = t_sec / 3600.0
    iso = 345.0 * torch.log10(8.0 * t_m + 1.0) + 20.0
    astm = 750.0 * (1.0 - torch.exp(-3.79553 * torch.sqrt(t_h))) + 170.41 * torch.sqrt(t_h) + 20.0
    hc = 1080.0 * (1.0 - 0.325 * torch.exp(-0.167 * t_m) - 0.675 * torch.exp(-2.5 * t_m)) + 20.0
    rws = _interp_torch(t_m, _RWS_T_MIN, _RWS_T_DEG)
    curves = torch.stack([iso, astm, hc, rws], dim=-1)
    return curves.gather(-1, fire_id.long().unsqueeze(-1)).squeeze(-1)


def load_multifire_dataset(data_path, train_fires, eval_fires=None, val_ratio=0.2, seed=123):
    """화재별 층화 train/val 분할 + 학습셋 기준 z-score 정규화.

    - 모든 화재를 같은 순서로 permutation 하므로, 같은 seed 면 각 화재의 검증 점은
      학습 화재 구성과 무관하게 항상 같다. (전체 학습 vs LOO 결과를 같은 점에서 비교 가능)
    - LOO 로 빠진 화재는 학습 분할을 쓰지 않고 검증 분할만 평가에 쓴다.
    - 정규화 통계는 학습 화재에서만 계산한다 (빠진 화재 정보가 새지 않도록).
    """
    eval_fires = list(eval_fires or train_fires)
    df = pd.read_csv(data_path)
    coords = df[["x", "y", "z", "t"]].values.astype(np.float32)
    T = df[["T"]].values.astype(np.float32)
    uvw = df[["ux", "uy", "uz"]].values.astype(np.float32)
    fid = df["fire_id"].values.astype(np.int64)

    missing = [f for f in train_fires if FIRE_ORDER.index(f) not in set(fid.tolist())]
    if missing:
        raise ValueError(f"데이터에 없는 학습 화재: {missing}")

    rng = np.random.default_rng(seed)
    tr_parts, va_parts = [], []
    for k, name in enumerate(FIRE_ORDER):
        idx = np.where(fid == k)[0]
        if len(idx) == 0:
            continue
        perm = rng.permutation(idx)
        n_val = int(val_ratio * len(idx))
        if name in train_fires:
            tr_parts.append(perm[n_val:])
        if name in eval_fires:
            va_parts.append(perm[:n_val])
    tr, va = np.concatenate(tr_parts), np.concatenate(va_parts)

    c_tr, T_tr, u_tr, f_tr = coords[tr], T[tr], uvw[tr], fid[tr]
    c_va, T_va, u_va, f_va = coords[va], T[va], uvw[va], fid[va]
    c_m, c_s = c_tr.mean(axis=0), c_tr.std(axis=0) + 1e-12
    T_m, T_s = float(T_tr.mean()), float(T_tr.std() + 1e-12)
    u_m, u_s = u_tr.mean(axis=0), u_tr.std(axis=0) + 1e-12
    eye = np.eye(N_FIRE, dtype=np.float32)

    T_range_f, u_range_f = {}, {}
    for k in np.unique(f_va):
        m = f_va == k
        T_range_f[int(k)] = float(T_va[m].max() - T_va[m].min())
        u_range_f[int(k)] = float(u_va[m].max() - u_va[m].min())

    nrm = lambda a, mu, sd: ((a - mu) / sd).astype(np.float32)  # noqa: E731
    return dict(
        c_tr_n=nrm(c_tr, c_m, c_s), T_tr_n=nrm(T_tr, T_m, T_s), u_tr_n=nrm(u_tr, u_m, u_s),
        f_tr_oh=eye[f_tr], fid_tr=f_tr,
        c_va_n=nrm(c_va, c_m, c_s), f_va_oh=eye[f_va], fid_va=f_va,
        c_tr=c_tr, T_tr=T_tr, u_tr=u_tr, c_va=c_va, T_va=T_va, u_va=u_va,
        c_m=c_m, c_s=c_s, T_m=T_m, T_s=T_s, u_m=u_m, u_s=u_s,
        T_range=float(T_va.max() - T_va.min()), u_range=float(u_va.max() - u_va.min()),
        T_range_f=T_range_f, u_range_f=u_range_f,
        train_fires=list(train_fires), eval_fires=eval_fires,
        stats={"c_m": c_m.tolist(), "c_s": c_s.tolist(), "T_m": T_m, "T_s": T_s,
               "u_m": u_m.tolist(), "u_s": u_s.tolist()},
    )


@torch.no_grad()
def evaluate_param(model, D, device):
    """전체 / 화재별 / 화재x시간구간 NMAE.

    화재별 NMAE 는 그 화재 검증셋의 범위로 정규화한다. 단일 화재 선행 모델의 NMAE 와
    같은 기준이라 '한 모델이 4종을 맡으면 얼마나 손해를 보나'를 직접 비교할 수 있다.
    모델 선택 지표(select)는 학습 화재들의 결합 NMAE 평균 - LOO 에서 빠진 화재는
    모델 선택에 쓰지 않는다 (쓰면 외삽 성능이 과대평가된다).
    """
    model.eval()
    c = torch.as_tensor(D["c_va_n"], dtype=torch.float32, device=device)
    f = torch.as_tensor(D["f_va_oh"], dtype=torch.float32, device=device)
    T_p, u_p = model(c, f)
    T_d = T_p.cpu().numpy() * D["T_s"] + D["T_m"]
    u_d = u_p.cpu().numpy() * D["u_s"] + D["u_m"]
    eT = np.abs(T_d - D["T_va"])[:, 0]
    eu = np.abs(u_d - D["u_va"])
    fid, t = D["fid_va"], D["c_va"][:, 3]

    def nmae(mask, k=None):
        Tr = D["T_range"] if k is None else D["T_range_f"][k]
        ur = D["u_range"] if k is None else D["u_range_f"][k]
        T_n = float(eT[mask].mean() / Tr)
        u_n = float(eu[mask].mean() / ur)
        return {"T": T_n, "u": u_n, "comb": 0.5 * T_n + 0.5 * u_n, "n": int(mask.sum())}

    R = {"overall": nmae(np.ones(len(fid), dtype=bool)), "per_fire": {}, "per_fire_time": {}}
    in_dist = []
    for k in np.unique(fid):
        k = int(k)
        name = FIRE_ORDER[k]
        m = fid == k
        r = nmae(m, k)
        r["split"] = "train" if name in D["train_fires"] else "held-out"
        R["per_fire"][name] = r
        if r["split"] == "train":
            in_dist.append(r["comb"])
        R["per_fire_time"][name] = {w: nmae(m & (t > lo) & (t <= hi), k)
                                    for w, (lo, hi) in TIME_WINDOWS.items()}
    R["select"] = float(np.mean(in_dist))
    return R
