#!/usr/bin/env bash
# Quick checks on the 4090 before the full benchmark (about 2-3 minutes).
#   bash bench/check_4090.sh
set -u
cd "$(dirname "$0")/.."
export DITTO_DEVICE=cuda
fail=0
run() { echo "== $*"; "$@" || { echo "FAILED: $*"; fail=1; }; }
run nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv
run python -c "import torch, tensorrt; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('tensorrt', tensorrt.__version__)"
run python bench/tests/test_parity.py --backend pytorch --seconds 3
run python bench/tests/test_parity.py --backend trt --seconds 3
# speed smoke: one clip, TensorRT, all modes
run python bench/bench.py --tag check_trt --backend trt --max_clips 1 --repeats 1 --save_videos 1
python bench/make_report.py check_trt | head -20
rm -f bench/results/check_trt.json   # smoke only; the real runs come from bench/run_all.sh
[ $fail -eq 0 ] && echo "ALL CHECKS PASSED. Next: CONTAINERS=\"<triton containers>\" bash bench/run_all.sh" || echo "SOME CHECKS FAILED"
