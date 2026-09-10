#!/usr/bin/env bash
# 다면 가열 정상상태 변형 2종 (MF-B, MF-C)에 대해 paper1~4 순차 실행
# (MF-A는 이미 완료 — 04_outputs/v3_fire_scenario/paper{1..4}_*/ 에 저장됨)
# 사용: bash run_papers_multiface.sh
set -u
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
PY="C:/Users/moonsunggyun/Desktop/defor_Current_Task/.venv/Scripts/python.exe"
ts() { date "+%H:%M:%S"; }

run_case() {
  local CASE=$1
  local LOG_DIR="logs_${CASE}"
  mkdir -p "$LOG_DIR"
  export DATA_CASE=$CASE
  echo "[$(ts)] === ${CASE} batch start ==="
  for p in paper1_coupled_baseline paper2_importance_sampling paper3_dynamic_weighting paper4_stability_analysis; do
    echo "[$(ts)] $p 시작"
    "$PY" -X utf8 -u "${p}.py" > "$LOG_DIR/${p}.log" 2>&1
    echo "[$(ts)] $p 완료 (exit=$?)"
  done
  echo "[$(ts)] === ${CASE} batch DONE ==="
}

run_case mf_high_contrast
run_case mf_cube

echo "[$(ts)] === ALL MULTIFACE VARIANTS DONE ==="
echo "출력:"
echo "  04_outputs/v3_fire_scenario/paper{1..4}_*_mf_high_contrast/"
echo "  04_outputs/v3_fire_scenario/paper{1..4}_*_mf_cube/"
