"""화재 조건 인코딩 3종 - one-hot / 연속(curve) / 정적 지문(static)  [후속연구 Dα 준비]

D₀ LOO 실험에서 one-hot 인코딩은 **원리상** 외삽이 불가능함이 확인됐다.
학습에서 빠진 화재의 입력 칸은 학습 내내 항상 0이므로 그 칸에 걸린 가중치는
기울기가 0이라 한 번도 갱신되지 않는다. 평가할 때 그 칸을 1로 켜면 모델은
초기 난수 방향으로 밀릴 뿐이다. (D0_REPORT.md 참조)

개요 6절 위험 대응표의 "one-hot 대신 곡선 파라미터(상승 속도·최고 온도) 연속 인코딩"을
구현한 것이다. 세 방식 모두 4차원을 써서 모델 구조·파라미터 수가 완전히 같다
-> 인코딩만 바꾼 효과를 그대로 비교할 수 있다.

  onehot : e_k                                          (D₀ baseline, 비교 기준)
  curve  : [현재 표면온도, 누적 평균 표면온도, 상승률, 곡선 최고온도]   <- 시간에 따라 변함
  static : [T_s(60s), T_s(150s), T_s(300s), T_s(600s)]                 <- 화재마다 상수

왜 curve 가 외삽될 수 있나:
  학습에 없던 화재도 "지금 표면이 몇 도이고 얼마나 빨리 오르는가"라는 같은 축 위의
  값으로 표현된다. ISO 834 를 빼고 학습해도 ASTM E119 가 비슷한 값을 차지하므로
  모델이 그 근방을 이미 배운 상태가 된다. one-hot 은 화재마다 축이 따로라 이게 불가능했다.

정규화에 데이터 통계가 아니라 고정 상수(T_NORM)를 쓰는 이유도 같다. 학습에 없던
화재가 같은 척도로 인코딩되어야 하기 때문이다.

curve 인코딩은 t 에 대해 미분 가능하다. PDE 잔차의 시간 미분이 "좌표 t 경로"와
"표면온도 경로"를 모두 타야 물리적으로 맞기 때문이다.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifire_common import FIRE_ORDER, N_FIRE, T_MAX_S, fire_curve_torch  # noqa: E402,F401

ENCODINGS = ("onehot", "curve", "static")
FEATURE_DIM = 4

T0 = 20.0           # 기준(초기) 온도 [C]
T_NORM = 1200.0     # 정규화 상수 - 4종 표준 화재의 최고 온도
RATE_DT = 5.0       # 상승률 전방차분 간격 [s]
N_MEAN_SAMPLE = 8   # 누적 평균 적분 표본 수 (중점법)
STATIC_TIMES = (60.0, 150.0, 300.0, 600.0)

_CACHE = {}


def _constants(device, dtype):
    """화재별 상수 - (곡선 최고온도[N_FIRE], 정적 지문[N_FIRE,4]). 장치별로 한 번만 계산."""
    key = (str(device), str(dtype))
    if key in _CACHE:
        return _CACHE[key]
    grid = torch.linspace(0.0, T_MAX_S, 1201, device=device, dtype=dtype)
    peaks, fingerprints = [], []
    ref_t = torch.tensor(STATIC_TIMES, device=device, dtype=dtype)
    for k in range(N_FIRE):
        peaks.append(fire_curve_torch(grid, torch.full_like(grid, k, dtype=torch.long)).max())
        fingerprints.append(
            fire_curve_torch(ref_t, torch.full((len(STATIC_TIMES),), k, device=device, dtype=torch.long)))
    out = (torch.stack(peaks), torch.stack(fingerprints))
    _CACHE[key] = out
    return out


def fire_features(t_sec, fire_id, mode, n_fire=N_FIRE):
    """(N,) 시간[s] 과 (N,) 화재 인덱스 -> (N, 4) 인코딩.

    mode='curve' 는 t_sec 에 대해 미분 가능하다 (t_sec 이 requires_grad 이면 경로가 이어진다).
    주의: ASTM E119 곡선에 sqrt(t) 가 있어 t=0 에서는 미분값이 발산한다. 물리 잔차에 쓰는
    collocation 점의 최소 시각은 0.7s 이고, t=0 인 초기조건 점은 미분이 필요 없으므로 문제없다.
    """
    if mode not in ENCODINGS:
        raise ValueError(f"알 수 없는 인코딩: {mode} (가능: {ENCODINGS})")
    device, dtype = t_sec.device, t_sec.dtype
    fid = fire_id.long()

    if mode == "onehot":
        return torch.eye(n_fire, device=device, dtype=dtype)[fid]

    peaks, fingerprints = _constants(device, dtype)
    if mode == "static":
        return (fingerprints[fid] - T0) / T_NORM

    # curve - 시간에 따라 변하는 연속 인코딩
    now = (fire_curve_torch(t_sec, fid) - T0) / T_NORM

    # 누적 평균: (1/t)∫[0,t] T_s dτ 를 중점법으로 근사. t 에 비례하는 표본점이라 미분 가능.
    fracs = (torch.arange(N_MEAN_SAMPLE, device=device, dtype=dtype) + 0.5) / N_MEAN_SAMPLE
    t_samples = t_sec.unsqueeze(-1) * fracs
    fid_rep = fid.unsqueeze(-1).expand_as(t_samples)
    mean_ts = fire_curve_torch(t_samples.reshape(-1), fid_rep.reshape(-1)).reshape(t_samples.shape).mean(-1)
    accum = (mean_ts - T0) / T_NORM

    # 상승률 [C/min] 정규화 - 전방차분
    rate = (fire_curve_torch(t_sec + RATE_DT, fid) - fire_curve_torch(t_sec, fid)) / RATE_DT * 60.0 / T_NORM

    peak = (peaks[fid] - T0) / T_NORM

    return torch.stack([now, accum, rate, peak], dim=-1)


def describe(mode, device="cpu"):
    """인코딩 값 요약 - 구현 점검용"""
    dev = torch.device(device)
    lines = [f"[{mode}] 화재별 인코딩 (t = 5s / 300s / 600s)"]
    for k, name in enumerate(FIRE_ORDER):
        row = []
        for t in (5.0, 300.0, 600.0):
            f = fire_features(torch.tensor([t], device=dev), torch.tensor([k], device=dev), mode)[0]
            row.append("[" + " ".join(f"{v:6.3f}" for v in f.tolist()) + "]")
        lines.append(f"  {name:<10} " + "  ".join(row))
    return "\n".join(lines)


if __name__ == "__main__":
    for m in ENCODINGS:
        print(describe(m))
        print()
