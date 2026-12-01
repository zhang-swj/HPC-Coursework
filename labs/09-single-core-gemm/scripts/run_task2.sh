#!/usr/bin/env bash
# run_task2.sh —— 任务2：N=512 行主序，5 组实现 GFLOPS 汇总（报告第 2 项表格）
#
# 表格行名与可执行文件对应关系：
#   MMult0.c -O0      -> test_mmult0_O0
#   编译器自动展开     -> test_mmult0_unroll_auto
#   内循环8路展开      -> test_unroll8
#   自动向量化         -> test_mmult0_vecauto
#   手动向量化         -> test_vector
#
# 用法: bash scripts/run_task2.sh [N]   （默认 512）
set -euo pipefail

N=${1:-512}

declare -a NAMES=(
    "MMult0.c -O0"
    "auto-unroll (compiler)"
    "manual unroll x8"
    "auto-vectorize (compiler)"
    "manual vectorize"
)
declare -a BINS=(
    "test_mmult0_O0"
    "test_mmult0_unroll_auto"
    "test_unroll8"
    "test_mmult0_vecauto"
    "test_vector"
)

printf "%-28s %12s %8s\n" "Implementation" "GFLOPS" "Status"
for i in "${!BINS[@]}"; do
    # 单个版本校验失败不中断整表（|| true），状态列会显示 FAIL
    out=$(./build/"${BINS[$i]}" "$N" "$N" "$N" || true)
    gflops=$(echo "$out" | cut -d, -f6)
    status=$(echo "$out" | cut -d, -f7)
    printf "%-28s %12s %8s\n" "${NAMES[$i]}" "$gflops" "$status"
done

echo
echo "报告'说明'栏编译选项（仅前两项对应行需要填写）："
echo "  编译器自动展开: -O3 -funroll-loops -mcpu=native"
echo "  自动向量化:     -O3 -ffast-math -mcpu=native"
echo "  其余行无需填写"
echo
echo "编译器优化报告文本（报告第 2 项截图用）："
echo "  build/unroll_report.txt   build/unroll_missed.txt   build/vec_report.txt"
