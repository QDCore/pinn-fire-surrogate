#!/usr/bin/env bash
# 밤새 돌릴 학습 큐 - 프로젝트 루트 기준으로 동작한다.
#
#   bash 01_followup/src/run_tonight.sh        # 전부      (약 8~9시간)
#   bash 01_followup/src/run_tonight.sh da     # Dα 만     (약 5~6시간)  <- 우선순위 높음
#   bash 01_followup/src/run_tonight.sh d0     # D₀ LOO 만 (약 2~3시간)
#   bash 01_followup/src/run_tonight.sh db     # Dβ 물리 잔차 2x2 절제 (약 7시간)  <- 다음 실험
#
# 모든 실행은 이어받기가 된다. 중간에 멈추거나 컴퓨터가 꺼져도 같은 명령을 다시 돌리면
# 끝난 실험은 건너뛰고(metrics.json 존재) 남은 것부터 이어간다.
# 로그는 화면과 01_followup/outputs/tonight_run.log 에 동시에 쌓인다.

set -u
cd "$(dirname "$0")/../.." || exit 1

PY=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
STAGE="${1:-all}"
LOG="01_followup/outputs/tonight_run.log"

run() {
    echo ""
    echo "##################### $* #####################"
    date "+시작 %Y-%m-%d %H:%M:%S"
    "$@"
}

{
    echo "학습 큐 시작 - 단계: $STAGE"

    # ── Dα: 연속 인코딩 (핵심 실험) ──
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "da" ]; then
        # 1) 전체 학습 - 연속 인코딩이 in-distribution 성능을 깎지 않는지 확인
        run $PY -X utf8 -u 01_followup/src/run_optionDa_encoding.py --fire-encoding curve
        # 2) LOO 4회 - 외삽이 실제로 살아나는지 확인
        for f in iso834 astm_e119 hc rws; do
            run $PY -X utf8 -u 01_followup/src/run_optionDa_encoding.py --fire-encoding curve --holdout "$f"
        done
    fi

    # ── Dβ: 물리 잔차 2x2 절제 실험 (HC 제외 조건에서) ──
    #   Dα 에서 유일하게 개선이 없던 HC 를 대상으로, 물리 제약의 두 축을 분리해 본다.
    #     축1 좌표계      : norm(선행, 유효 확산계수 1/9600) vs phys(실제 좌표)
    #     축2 LBFGS 물리  : 미포함(선행 - 최종 모델이 순수 데이터 적합) vs 포함
    #   norm+미포함 칸은 이미 Da_curve_loo-hc_seed42 (8.89%) 로 확보돼 있다.
    if [ "$STAGE" = "db" ]; then
        run $PY -X utf8 -u 01_followup/src/run_optionDa_encoding.py             --fire-encoding curve --physics-coords phys --holdout hc                    # 약 1시간
        run $PY -X utf8 -u 01_followup/src/run_optionDa_encoding.py             --fire-encoding curve --physics-coords phys --lbfgs-physics --holdout hc    # 약 3시간
        run $PY -X utf8 -u 01_followup/src/run_optionDa_encoding.py             --fire-encoding curve --physics-coords norm --lbfgs-physics --holdout hc    # 약 3시간
    fi

    # ── D₀: one-hot LOO 나머지 (비교표 왼쪽 열 채우기) ──
    if [ "$STAGE" = "all" ] || [ "$STAGE" = "d0" ]; then
        for f in hc rws; do
            run $PY -X utf8 -u 01_followup/src/run_optionD0_baseline.py --holdout "$f"
        done
    fi

    echo ""
    echo "##################### 전부 완료 #####################"
    date "+종료 %Y-%m-%d %H:%M:%S"
} 2>&1 | tee "$LOG"
