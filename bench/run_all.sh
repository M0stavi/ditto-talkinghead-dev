#!/usr/bin/env bash
# Runs a config matrix of bench/bench.py, one config at a time; logs to logs/bench_<tag>.log.
#
#   bench/run_all.sh                                   # Mac default matrix (PyTorch on MPS)
#   CONTAINERS="<triton containers>" bench/run_all.sh  # 4090 default matrix (TensorRT + one PyTorch reference)
#   CONFIGS="t1:trt:10:70:1920:off" bench/run_all.sh    # any custom list
#
# Config format: tag:backend:steps:overlap:size:liveliness[:repeats]
#   backend pytorch|trt, overlap 70 -> 10-frame (0.4 s) chunks, size 1920 = photo size, liveliness off|c3
# Env:
#   PY          python to use (default: python on PATH)
#   LOCK        command prefix that serialises GPU jobs (Mac default: our locked_run.py if present)
#   CONTAINERS  docker containers to pause while benchmarking (4090: the Triton containers); unpaused on exit
#   EXTRA       extra bench.py args for every config, e.g. "--max_clips 3"
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
PY=${PY:-python}
MAC_LOCK=/Users/reve/Desktop/officeProjects/videoBot/MoDA/emotion_output/_work/locked_run.py
if [ -z "${LOCK+x}" ]; then LOCK=""; [ -f "$MAC_LOCK" ] && LOCK="python3 $MAC_LOCK"; fi
if [ -n "${CONTAINERS:-}" ]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  resume() { docker unpause $CONTAINERS >/dev/null 2>&1; echo "RESUMED containers $(date +%T)"; }
  trap resume EXIT INT TERM
  docker pause $CONTAINERS && echo "PAUSED containers $(date +%T)"
  sleep 3
fi
MAC_CONFIGS="mac_s10_o70:pytorch:10:70:1920:off mac_s5_o70:pytorch:5:70:1920:off mac_s10_o60:pytorch:10:60:1920:off mac_s10_o70_512:pytorch:10:70:512:off mac_s10_o70_c3:pytorch:10:70:1920:c3"
# 4090: TensorRT (the shipped online setting first), then the levers that matter for RTF / latency, PyTorch for reference
CUDA_CONFIGS="g4090_trt_s10_o70:trt:10:70:1920:off g4090_trt_s5_o70:trt:5:70:1920:off g4090_trt_s10_o60:trt:10:60:1920:off g4090_trt_s10_o70_512:trt:10:70:512:off g4090_trt_s10_o70_c3:trt:10:70:1920:c3 g4090_pt_s10_o70:pytorch:10:70:1920:off"
if [ -z "${CONFIGS:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then CONFIGS=$CUDA_CONFIGS; else CONFIGS=$MAC_CONFIGS; fi
fi
for cfg in $CONFIGS; do
  IFS=: read -r tag backend steps overlap size live reps <<< "$cfg"
  echo "START $tag $(date +%T)"
  $LOCK $PY bench/bench.py --tag "$tag" --backend "$backend" --steps "$steps" --overlap "$overlap" --size "$size" \
    --liveliness "$live" --repeats "${reps:-${REPEATS:-2}}" ${EXTRA:-} > "logs/bench_$tag.log" 2>&1 \
    && echo "DONE $tag $(date +%T)" || echo "FAILED $tag (see logs/bench_$tag.log)"
done
echo ALL_DONE
