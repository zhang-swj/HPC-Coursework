#!/usr/bin/env bash
# run_task4.sh —— 综合优化（分块+重排+向量化），
#                  规模遍历 $SIZES，结果写入 build/task4.csv（含表头）
#
# 用法: bash tools/run_task4.sh
#       SIZES="256 512 1024" bash tools/run_task4.sh   （自定义规模）
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$SCRIPT_DIR")
BUILD="$ROOT/build"

SIZES=${SIZES:-"128 256 512 768 1024"}

mkdir -p "$BUILD"
echo "M,N,K,block,time_s,gflops,status" > "$BUILD/task4.csv"

for n in $SIZES; do
    printf "N=%-5s " "$n"
    out=$("$BUILD/test_pack_simd" "$n" "$n" "$n" || true)
    echo "$out" | tee -a "$BUILD/task4.csv"
done

echo
echo "完成: build/task4.csv"
echo "画图: python3 tools/plot_gflops.py"
