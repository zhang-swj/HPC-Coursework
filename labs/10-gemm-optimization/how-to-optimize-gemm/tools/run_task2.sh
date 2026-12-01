#!/usr/bin/env bash
# run_task2.sh —— 五组实现对比（报告第 2 项表格），默认 N=512
#
# 表格行与可执行文件对应：
#   MMult_naive.c -O0        -> test_naive_O0
#   编译器自动展开 -O3        -> test_naive_autounroll
#   手动 8 路展开            -> test_unroll8
#   编译器自动向量化 -O3     -> test_naive_autovec
#   手动向量化               -> test_simd
#
# 用法: bash tools/run_task2.sh [N]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$SCRIPT_DIR")
N=${1:-512}

declare -a NAMES=(
    "MMult_naive.c -O0"
    "auto-unroll (compiler)"
    "manual unroll x8"
    "auto-vectorize (compiler)"
    "manual vectorize"
)
declare -a BINS=(
    "test_naive_O0"
    "test_naive_autounroll"
    "test_unroll8"
    "test_naive_autovec"
    "test_simd"
)

printf "%-28s %12s %8s\n" "Implementation" "GFLOPS" "Status"
for i in "${!BINS[@]}"; do
    # 单个版本校验失败不中断整表（|| true），状态列会显示 FAIL
    out=$("$ROOT/build/${BINS[$i]}" "$N" "$N" "$N" || true)
    gflops=$(echo "$out" | cut -d, -f6)
    status=$(echo "$out" | cut -d, -f7)
    printf "%-28s %12s %8s\n" "${NAMES[$i]}" "$gflops" "$status"
done

echo
echo "报告'说明'栏编译选项（仅自动展开 / 自动向量化两行需要填）："
echo "  编译器自动展开: -O3 -funroll-loops -mcpu=native"
echo "  自动向量化:     -O3 -ffast-math -mcpu=native"
echo
echo "编译器优化报告文本（截图用）：build/unroll_report.txt build/unroll_missed.txt build/vec_report.txt"
