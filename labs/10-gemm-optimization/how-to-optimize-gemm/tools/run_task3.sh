#!/usr/bin/env bash
# run_task3.sh —— 只对 C 分 b×b 块，b 遍历 {4,8,16,32,64}，
#                  规模遍历 $SIZES，结果写入 build/task3.csv（含表头）
#
# 用法: bash tools/run_task3.sh
#       SIZES="256 512 1024" bash tools/run_task3.sh   （自定义规模）
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$SCRIPT_DIR")
BUILD="$ROOT/build"

SIZES=${SIZES:-"128 256 512 768 1024"}
BLOCKS="4 8 16 32 64"

mkdir -p "$BUILD"
echo "M,N,K,block,time_s,gflops,status" > "$BUILD/task3.csv"

for n in $SIZES; do
    for b in $BLOCKS; do
        printf "N=%-5s b=%-3s " "$n" "$b"
        out=$("$BUILD/test_block" "$n" "$n" "$n" "$b" || true)
        echo "$out" | tee -a "$BUILD/task3.csv"
    done
done

echo
echo "完成: build/task3.csv"
echo "画图: python3 tools/plot_gflops.py"
