#!/usr/bin/env bash
# run_task3.sh —— 任务3：只对 C 分 b×b 块，b 遍历 {4,8,16,32,64}，
#                  规模遍历 $SIZES，结果写入 build/task3.csv（含表头）
#
# 用法: bash scripts/run_task3.sh
#       SIZES="256 512 1024" bash scripts/run_task3.sh   （自定义规模）
set -euo pipefail

SIZES=${SIZES:-"128 256 512 768 1024"}
BLOCKS="4 8 16 32 64"

mkdir -p build
echo "M,N,K,block,time_s,gflops,status" > build/task3.csv

for n in $SIZES; do
    for b in $BLOCKS; do
        printf "N=%-5s b=%-3s " "$n" "$b"
        out=$(./build/test_block "$n" "$n" "$n" "$b" || true)
        echo "$out" | tee -a build/task3.csv
    done
done

echo
echo "完成: build/task3.csv"
echo "画图: python3 scripts/plot_gflops.py"
