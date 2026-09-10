#!/usr/bin/env bash
# Case 4 (uniform_fire_cylinder, 과도 가열 + 원통 형상) 4편 순차 실행
# 사용: bash run_papers_case4.sh
set -u
export DATA_CASE=case4_uniform_fire_cylinder
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1

PY="C:/Users/moonsunggyun/Desktop/defor_Current_Task/.venv/Scripts/python.exe"
LOG_DIR="logs_case4"
mkdir -p "$LOG_DIR"

ts() { date "+%H:%M:%S"; }

echo "[$(ts)] === Case 4 (uniform_fire_cylinder) batch start ==="

echo "[$(ts)] paper1 시작"
"$PY" -X utf8 -u paper1_coupled_baseline.py > "$LOG_DIR/paper1.log" 2>&1
echo "[$(ts)] paper1 완료 (exit=$?)"

echo "[$(ts)] paper2 시작"
"$PY" -X utf8 -u paper2_importance_sampling.py > "$LOG_DIR/paper2.log" 2>&1
echo "[$(ts)] paper2 완료 (exit=$?)"

echo "[$(ts)] paper3 시작"
"$PY" -X utf8 -u paper3_dynamic_weighting.py > "$LOG_DIR/paper3.log" 2>&1
echo "[$(ts)] paper3 완료 (exit=$?)"

echo "[$(ts)] paper4 시작"
"$PY" -X utf8 -u paper4_stability_analysis.py > "$LOG_DIR/paper4.log" 2>&1
echo "[$(ts)] paper4 완료 (exit=$?)"

echo "[$(ts)] === Case 4 batch DONE ==="
echo "출력 디렉터리:"
echo "  04_outputs/v3_fire_scenario/paper1_coupled_case4_uniform_fire_cylinder/"
echo "  04_outputs/v3_fire_scenario/paper2_importance_sampling_case4_uniform_fire_cylinder/"
echo "  04_outputs/v3_fire_scenario/paper3_dynamic_weighting_case4_uniform_fire_cylinder/"
echo "  04_outputs/v3_fire_scenario/paper4_stability_case4_uniform_fire_cylinder/"
