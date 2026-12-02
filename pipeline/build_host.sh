#!/bin/bash
# Build the host-side binaries used by the evaluation scripts (60 Hz and 50 Hz notch variants).
set -e
cd "$(dirname "$0")/c"
gcc -O2 -o ecg_host host_main.c ecg_pipeline.c -lm
gcc -O2 -DECG_COEFFS_50HZ -o ecg_host50 host_main.c ecg_pipeline.c -lm
gcc -O2 -DWITH_FOREST -o ecg_host_cls host_main.c ecg_pipeline.c -lm
echo "built ecg_host, ecg_host50, ecg_host_cls in $(pwd)"
