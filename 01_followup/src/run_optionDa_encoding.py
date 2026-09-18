"""Phase Dα - 화재 조건 인코딩 교체 실험  [후속연구 W3]

D₀(one-hot)에서 LOO 외삽이 구조적으로 불가능함을 확인한 뒤, 개요 6절 위험 대응표의
"곡선 파라미터 연속 인코딩"을 적용한 버전. 학습 절차는 D₀와 완전히 동일하고
**화재 조건을 모델에 넣는 방식만** 다르다 (셋 다 4차원이라 파라미터 수도 동일).

  --fire-encoding onehot : D₀ 재현 (비교 기준)
  --fire-encoding curve  : 연속 인코딩 (주 제안)
  --fire-encoding static : 정적 곡선 지문

사용법 (프로젝트 루트에서):
  python -u 01_followup/src/run_optionDa_encoding.py --fire-encoding curve
  python -u 01_followup/src/run_optionDa_encoding.py --fire-encoding curve --holdout iso834

중단 후 같은 명령을 다시 실행하면 마지막 체크포인트부터 이어서 학습한다.
metrics.json 이 있으면 완료로 보고 건너뛴다 (--no-resume 으로 무시).

※ run_optionD0_baseline.py 와 학습 루프가 겹친다. D₀ LOO 실행이 도는 동안 기존 파일을
   건드리지 않으려고 새 파일로 분리했다. LOO 가 끝나면 이 파일로 일원화할 것.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fire_encoding import ENCODINGS, FEATURE_DIM, describe, fire_features  # noqa: E402
from multifire_common import (  # noqa: E402
    FIRE_LABEL, FIRE_ORDER, T_REF, TIME_WINDOWS, L_DOMAIN, T_MAX_S,
    CoupledPINN_4D_Param, equilibrium_residual_4d, evaluate_param, fire_curve_torch,
    heat_transient_residual, heat_transient_residual_per_point, load_multifire_dataset,
    sample_ic_coords,
)
from physics_scaled import (  # noqa: E402
    equilibrium_residual_phys, heat_residual_phys, heat_residual_phys_per_point,
)

# -- 선행 Option ABC / D₀ 와 동일한 설정 --
BATCH = 2048
N_COLLO_BASE = 1024
N_DENSE = 8000
RAR_TOPM = 512
WARMUP = 100
N_IC = 512
N_BC = 512
W_DATA, W_HEAT, W_EQ, W_IC, W_BC = 1.0, 1e-4, 1e-4, 1e-2, 1e-2

REPRO_BASELINE = {
    "iso834_single_seed42": 0.0008958933176472783,
    "d0_onehot_all_seed42": 0.000754,
    "d0_onehot_loo_iso834_heldout": 0.187968,
}


def pct(x):
    return f"{x * 100:.4f}%"


def parse_args():
    ap = argparse.ArgumentParser(description="Phase Dα 화재 인코딩 실험")
    ap.add_argument("--data", default="01_followup/data/multifire/multifire_all.csv")
    ap.add_argument("--fire-encoding", choices=ENCODINGS, default="curve")
    ap.add_argument("--physics-coords", choices=("norm", "phys"), default="norm",
                    help="PDE 잔차의 미분 좌표계. norm=선행과 동일(정규화 좌표), phys=실제 좌표(m,s)")
    ap.add_argument("--w-heat", type=float, default=1.0, help="열전도 손실 가중치 배율")
    ap.add_argument("--w-eq", type=float, default=1.0, help="평형 손실 가중치 배율")
    ap.add_argument("--lbfgs-physics", action="store_true",
                    help="LBFGS 단계에도 물리 항을 포함한다. 선행은 데이터 손실만 쓰므로 "
                         "최종 모델이 순수 데이터 적합이 된다 - 그 구조를 바꾸는 옵션")
    ap.add_argument("--holdout", choices=FIRE_ORDER, default=None,
                    help="LOO 실험: 이 화재를 학습에서 빼고 평가만 한다")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs-adam", type=int, default=500)
    ap.add_argument("--lbfgs-steps", type=int, default=250)
    ap.add_argument("--rar-refresh", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default="01_followup/outputs")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="(테스트용) 이 Adam epoch 뒤 체크포인트를 남기고 중단")
    return ap.parse_args()


def train(args, tag, out, train_fires, device):
    seed, enc = args.seed, args.fire_encoding
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = load_multifire_dataset(args.data, train_fires, FIRE_ORDER, val_ratio=0.2, seed=seed)

    model = CoupledPINN_4D_Param(n_fire=FEATURE_DIM).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    held = [f for f in FIRE_ORDER if f not in train_fires]
    print("=" * 70)
    print(f"[{tag}] 인코딩={enc}  물리좌표={args.physics_coords}  device={device}")
    print(f"  학습 화재: {[FIRE_LABEL[f] for f in train_fires]}")
    if held:
        print(f"  LOO 제외: {[FIRE_LABEL[f] for f in held]}")
    print(f"  train N={len(D['c_tr_n'])}  val N={len(D['c_va_n'])}  params={n_params:,}")
    print(describe(enc, device))
    print("=" * 70, flush=True)

    def to_t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    c_tr_t = to_t(D["c_tr_n"])
    T_tr_t, u_tr_t = to_t(D["T_tr_n"]), to_t(D["u_tr_n"])
    fid_tr_t = torch.as_tensor(D["fid_tr"], device=device, dtype=torch.long)
    T_s_t, T_m_t = torch.tensor(D["T_s"], device=device), torch.tensor(D["T_m"], device=device)
    u_s_t, u_m_t = to_t(D["u_s"]), to_t(D["u_m"])
    N = len(c_tr_t)
    c_s_t_scale, c_m_t_shift = float(D["c_s"][3]), float(D["c_m"][3])
    c_s_vec = to_t(D["c_s"])                      # 실제 좌표 잔차용 스케일 (x,y,z,t)
    if args.physics_coords == "phys":
        def heat_res(T, c):      return heat_residual_phys(T, c, c_s_vec)
        def heat_res_pp(T, c):   return heat_residual_phys_per_point(T, c, c_s_vec)
        def eq_res(T, u, c):     return equilibrium_residual_phys(T, u, c, c_s_vec)
    else:
        heat_res, heat_res_pp, eq_res = (heat_transient_residual,
                                         heat_transient_residual_per_point,
                                         equilibrium_residual_4d)

    # 학습·검증 데이터의 화재 인코딩 (시간 미분이 필요 없으므로 미리 계산)
    with torch.no_grad():
        f_tr_t = fire_features(to_t(D["c_tr"][:, 3]), fid_tr_t, enc)
        f_va_t = fire_features(to_t(D["c_va"][:, 3]),
                               torch.as_tensor(D["fid_va"], device=device, dtype=torch.long), enc)
    # evaluate_param 은 D['f_va_oh'] 를 화재 입력으로 쓴다 -> 선택한 인코딩으로 교체
    D["f_va_oh"] = f_va_t.cpu().numpy()

    train_fid = torch.as_tensor([FIRE_ORDER.index(f) for f in train_fires], device=device)

    def rand_fire(n):
        return train_fid[torch.randint(len(train_fid), (n,), device=device)]

    def feats_from_norm(c_norm, fid):
        """정규화 좌표에서 물리 시간을 복원해 인코딩 계산.
        curve 인코딩은 여기서 t 로의 미분 경로가 이어진다 (PDE 잔차에 필요)."""
        return fire_features(c_norm[:, 3] * c_s_t_scale + c_m_t_shift, fid, enc)

    def sample_bc_coords(n):
        n_per_face = n // 6
        coords_phys = []
        for axis in range(3):
            for side in (0.0, L_DOMAIN):
                pts = np.random.uniform(0, L_DOMAIN, (n_per_face, 3)).astype(np.float32)
                pts[:, axis] = side
                t = np.random.uniform(0, T_MAX_S, n_per_face).astype(np.float32)
                coords_phys.append(np.column_stack([pts, t]))
        coords_phys = np.concatenate(coords_phys, axis=0).astype(np.float32)
        return to_t((coords_phys - D["c_m"]) / D["c_s"]), to_t(coords_phys[:, 3])

    opt = optim.Adam(model.parameters(), lr=1e-3)
    sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=150, T_mult=2, eta_min=1e-5)
    rng = np.random.default_rng(seed)
    collo_idx = torch.arange(N, device=device)
    state = {"phase": "adam", "epoch": 0, "lbfgs_step": 0, "best": float("inf"),
             "best_epoch": -1, "log": [], "elapsed": 0.0}

    ckpt_path = out / "last.pt"
    if ckpt_path.exists() and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        collo_idx = ck["collo_idx"].to(device)
        rng.bit_generator.state = ck["np_gen_state"]
        np.random.set_state(ck["np_global_state"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if torch.cuda.is_available() and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        state = ck["state"]
        print(f"[{tag}] 체크포인트에서 재개: phase={state['phase']} epoch={state['epoch']} "
              f"lbfgs_step={state['lbfgs_step']} (누적 {state['elapsed'] / 60:.1f}분)")
        if state["phase"] == "lbfgs":
            print("  ※ LBFGS 이력은 저장하지 않으므로 현재 가중치에서 LBFGS를 새로 시작한다")

    seg_start = [time.time()]

    def tick():
        now = time.time()
        state["elapsed"] += now - seg_start[0]
        seg_start[0] = now

    def save_ckpt():
        tick()
        tmp = out / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "collo_idx": collo_idx.cpu(),
                    "np_gen_state": rng.bit_generator.state,
                    "np_global_state": np.random.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "state": state}, tmp)
        tmp.replace(ckpt_path)

    def eval_full(ep, loss_val, phase):
        R = evaluate_param(model, D, device)
        if R["select"] < state["best"]:
            state["best"], state["best_epoch"] = R["select"], ep
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "phase": phase,
                        "metrics": R, "stats": D["stats"], "train_fires": train_fires,
                        "fire_encoding": enc}, out / "best_model.pt")
        row = {"epoch": ep, "phase": phase, "loss": loss_val, "select": R["select"],
               "overall_comb": R["overall"]["comb"]}
        for name, r in R["per_fire"].items():
            row[f"{name}_T"], row[f"{name}_u"], row[f"{name}_comb"] = r["T"], r["u"], r["comb"]
        state["log"].append(row)
        fires = "  ".join(f"{FIRE_LABEL[n]}{'*' if r['split'] == 'held-out' else ''} {r['comb'] * 100:.3f}"
                          for n, r in R["per_fire"].items())
        tick()
        print(f"  [{phase} {ep:4d}] sel={pct(R['select'])} | {fires} | 경과 {state['elapsed'] / 60:.1f}분",
              flush=True)

    # ---------------- Adam ----------------
    if state["phase"] == "adam":
        for epoch in range(state["epoch"], args.epochs_adam):
            if epoch > 0 and epoch % args.rar_refresh == 0:
                cand = torch.randperm(N, device=device)[:N_DENSE]
                c_cand = c_tr_t[cand].detach().clone().requires_grad_(True)
                T_n_c, _ = model(c_cand, feats_from_norm(c_cand, fid_tr_t[cand]))
                score = heat_res_pp(T_n_c * T_s_t + T_m_t, c_cand)
                top = torch.topk(score, min(RAR_TOPM, len(score))).indices
                collo_idx = torch.unique(torch.cat([collo_idx, cand[top]]))
                del c_cand, T_n_c, score

            perm = torch.as_tensor(rng.permutation(N), device=device, dtype=torch.long)
            ramp = min(1.0, epoch / max(1, WARMUP))
            w_h, w_e = W_HEAT * ramp * args.w_heat, W_EQ * ramp * args.w_eq
            w_i, w_bc = W_IC * ramp, W_BC * ramp
            el, nb = 0.0, 0
            for start in range(0, N, BATCH):
                idx = perm[start:start + BATCH]
                model.train()
                opt.zero_grad()
                T_pred, u_pred = model(c_tr_t[idx], f_tr_t[idx])
                loss = W_DATA * (torch.mean((T_pred - T_tr_t[idx]) ** 2)
                                 + torch.mean((u_pred - u_tr_t[idx]) ** 2))
                if w_h > 0:
                    pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:N_COLLO_BASE]]
                    c_sub = c_tr_t[pick].detach().clone().requires_grad_(True)
                    T_sub, u_sub = model(c_sub, feats_from_norm(c_sub, fid_tr_t[pick]))
                    T_phys = T_sub * T_s_t + T_m_t
                    u_phys = u_sub * u_s_t + u_m_t
                    L_h = heat_res(T_phys, c_sub)
                    L_e = eq_res(T_phys, u_phys, c_sub)
                    c_ic = sample_ic_coords(D, N_IC, device)
                    fid_ic = rand_fire(N_IC)
                    with torch.no_grad():   # t=0 에서 sqrt 미분 발산을 피한다 (IC 는 미분 불필요)
                        f_ic = fire_features(torch.zeros(N_IC, device=device), fid_ic, enc)
                    T_ic_n, _ = model(c_ic, f_ic)
                    L_i = torch.mean((T_ic_n * T_s_t + T_m_t - T_REF) ** 2) / (D["T_s"] ** 2 + 1e-12)
                    loss = loss + w_h * L_h + w_e * L_e + w_i * L_i
                if w_bc > 0:
                    c_bc, t_bc = sample_bc_coords(N_BC)
                    fid_bc = rand_fire(len(c_bc))
                    with torch.no_grad():
                        f_bc = fire_features(t_bc, fid_bc, enc)
                    T_bc_n, _ = model(c_bc, f_bc)
                    T_bc = T_bc_n.squeeze(-1) * T_s_t + T_m_t
                    L_bc = torch.mean((T_bc - fire_curve_torch(t_bc, fid_bc)) ** 2) / (D["T_s"] ** 2 + 1e-12)
                    loss = loss + w_bc * L_bc
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                el += float(loss.detach())
                nb += 1
            sch.step()
            state["epoch"] = epoch + 1
            if epoch % 50 == 0 or epoch == args.epochs_adam - 1:
                eval_full(epoch, el / nb, "adam")
            if (epoch + 1) % args.ckpt_every == 0 or epoch == args.epochs_adam - 1:
                save_ckpt()
            if args.stop_after is not None and epoch == args.stop_after:
                save_ckpt()
                print(f"[{tag}] --stop-after {args.stop_after}: 체크포인트 저장 후 중단")
                return
        state["phase"], state["lbfgs_step"] = "lbfgs", 0
        save_ckpt()

    # ---------------- LBFGS (데이터 손실만, 선행과 동일) ----------------
    lbfgs = optim.LBFGS(model.parameters(), lr=0.5, max_iter=20, history_size=100,
                        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    # LBFGS 에 물리 항을 넣을 경우, 목적함수가 매 호출마다 흔들리면 line search 가 깨진다.
    # 따라서 collocation/IC/BC 점을 한 번만 뽑아 고정한다.
    if args.lbfgs_physics:
        _pick = collo_idx[torch.randperm(len(collo_idx), device=device)[:1024]]
        _c_lb = c_tr_t[_pick].detach().clone().requires_grad_(True)
        _fid_lb = fid_tr_t[_pick]
        _c_ic = sample_ic_coords(D, N_IC, device)
        with torch.no_grad():
            _f_ic = fire_features(torch.zeros(N_IC, device=device), rand_fire(N_IC), enc)
        _c_bc, _t_bc = sample_bc_coords(N_BC)
        _fid_bc = rand_fire(len(_c_bc))
        with torch.no_grad():
            _f_bc = fire_features(_t_bc, _fid_bc, enc)
            _bc_target = fire_curve_torch(_t_bc, _fid_bc)
        print(f"  LBFGS 물리 항 활성 (collocation {len(_pick)}점 고정)", flush=True)

    def closure():
        lbfgs.zero_grad()
        T_pred, u_pred = model(c_tr_t, f_tr_t)
        l_ = torch.mean((T_pred - T_tr_t) ** 2) + torch.mean((u_pred - u_tr_t) ** 2)
        if args.lbfgs_physics:
            T_s_, u_s_ = model(_c_lb, feats_from_norm(_c_lb, _fid_lb))
            Tp_, up_ = T_s_ * T_s_t + T_m_t, u_s_ * u_s_t + u_m_t
            l_ = l_ + W_HEAT * args.w_heat * heat_res(Tp_, _c_lb)
            l_ = l_ + W_EQ * args.w_eq * eq_res(Tp_, up_, _c_lb)
            T_ic_, _ = model(_c_ic, _f_ic)
            l_ = l_ + W_IC * torch.mean((T_ic_ * T_s_t + T_m_t - T_REF) ** 2) / (D["T_s"] ** 2 + 1e-12)
            T_bc_, _ = model(_c_bc, _f_bc)
            l_ = l_ + W_BC * torch.mean((T_bc_.squeeze(-1) * T_s_t + T_m_t - _bc_target) ** 2) / (D["T_s"] ** 2 + 1e-12)
        l_.backward()
        return l_

    for step in range(state["lbfgs_step"], args.lbfgs_steps):
        l_val = float(lbfgs.step(closure).detach())
        state["lbfgs_step"] = step + 1
        if step % 25 == 0 or step == args.lbfgs_steps - 1:
            eval_full(args.epochs_adam + step, l_val, "lbfgs")
        if (step + 1) % args.ckpt_every == 0 or step == args.lbfgs_steps - 1:
            save_ckpt()

    # ---------------- 마무리 ----------------
    tick()
    best = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    R = evaluate_param(model, D, device)
    pd.DataFrame(state["log"]).to_csv(out / "training_log.csv", index=False)
    save_figure(R, out / "nmae_by_fire_time.png", tag)
    report(R, tag, state, enc)
    metrics = {
        "phase": "Db" if args.physics_coords == "phys" else "Da", "tag": tag, "seed": seed,
        "fire_encoding": enc, "physics_coords": args.physics_coords,
        "w_heat_mult": args.w_heat, "w_eq_mult": args.w_eq, "lbfgs_physics": args.lbfgs_physics,
        "train_fires": train_fires, "held_out": held,
        "n_train": int(len(D["c_tr_n"])), "n_val": int(len(D["c_va_n"])), "n_params": int(n_params),
        "epochs_adam": args.epochs_adam, "lbfgs_steps": args.lbfgs_steps,
        "best_epoch": state["best_epoch"], "elapsed_min": state["elapsed"] / 60,
        "select_metric": "학습 화재들의 화재별 결합 NMAE 평균 (LOO 제외 화재는 모델 선택에 쓰지 않음)",
        "nmae_normalization": "화재별 NMAE 는 해당 화재 검증셋 범위로 정규화",
        "result": R,
        "repro_baseline": REPRO_BASELINE,
    }
    with open(out / "metrics.json", "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2, ensure_ascii=False)
    ckpt_path.unlink(missing_ok=True)
    print(f"\n저장: {out}")


def report(R, tag, state, enc):
    print("\n" + "=" * 70)
    print(f"[{tag}] 최종 결과  인코딩={enc}  (best @ {state['best_epoch']}, {state['elapsed'] / 60:.1f}분)")
    print("=" * 70)
    print(f"{'화재':<12}{'구분':<10}{'T NMAE':>11}{'u NMAE':>11}{'결합':>11}")
    for n, r in R["per_fire"].items():
        print(f"{FIRE_LABEL[n]:<12}{r['split']:<10}{pct(r['T']):>11}{pct(r['u']):>11}{pct(r['comb']):>11}")
    print(f"\n모델 선택 지표(학습 화재 평균 결합): {pct(R['select'])}")
    held = [n for n, r in R["per_fire"].items() if r["split"] == "held-out"]
    if held:
        print(f"D₀(one-hot) LOO ISO 834 제외 시 held-out 결합: 18.7968%  <- 비교 기준")
    wins = list(TIME_WINDOWS)
    print("\n시간 구간별 T NMAE")
    print(f"{'화재':<12}" + "".join(f"{w:>17}" for w in wins))
    for n in R["per_fire"]:
        print(f"{FIRE_LABEL[n]:<12}" + "".join(f"{pct(R['per_fire_time'][n][w]['T']):>17}" for w in wins))


def save_figure(R, path, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fires, wins = list(R["per_fire"]), list(TIME_WINDOWS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "T", "Temperature NMAE [%]"), (axes[1], "u", "Displacement NMAE [%]")):
        x = np.arange(len(fires))
        w = 0.8 / len(wins)
        for i, win in enumerate(wins):
            ax.bar(x + (i - (len(wins) - 1) / 2) * w,
                   [R["per_fire_time"][f][win][key] * 100 for f in fires], w, label=win)
        ax.set_xticks(x)
        ax.set_xticklabels([FIRE_LABEL[f] + ("\n(held-out)" if R["per_fire"][f]["split"] == "held-out" else "")
                            for f in fires])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{tag} - NMAE by fire and time window")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    train_fires = [f for f in FIRE_ORDER if f != args.holdout]
    suffix = f"loo-{args.holdout}" if args.holdout else "all"
    prefix = "Db" if args.physics_coords == "phys" else "Da"
    pt = "_phys" if args.physics_coords == "phys" else ""
    extra = ""
    if args.lbfgs_physics:
        extra += "_lb"
    if args.w_heat != 1.0:
        extra += f"_wh{args.w_heat:g}"
    if args.w_eq != 1.0:
        extra += f"_we{args.w_eq:g}"
    tag = args.tag or f"{prefix}_{args.fire_encoding}{pt}{extra}_{suffix}_seed{args.seed}"
    out = Path(args.out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists() and not args.no_resume:
        print(f"[{tag}] 이미 완료됨 (metrics.json 존재) - 건너뜀. 다시 돌리려면 --no-resume")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train(args, tag, out, train_fires, device)


if __name__ == "__main__":
    main()
