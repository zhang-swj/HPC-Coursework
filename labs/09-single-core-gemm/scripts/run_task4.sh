#!/usr/bin/env bash
# run_task4.sh —— 任务4：综合优化（分块+重排+向量化），
#                  规模遍历 $SIZES，结果写入 build/task4.csv（含表头）
#
# 用法: bash scripts/run_task4.sh
#       SIZES="256 512 1024" bash scripts/run_task4.sh   （自定义规模）
set -euo pipefail

SIZES=${SIZES:-"128 256 512 768 1024"}

mkdir -p build
echo "M,N,K,block,time_s,gflops,status" > build/task4.csv

for n in $SIZES; do
    printf "N=%-5s " "$n"
    out=$(./build/test_final "$n" "$n" "$n" || true)
    echo "$out" | tee -a build/task4.csv
done

echo
echo "完成: build/task4.csv"
echo "画图: python3 scripts/plot_gflops.py"
