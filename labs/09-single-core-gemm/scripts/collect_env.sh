#!/usr/bin/env bash
# collect_env.sh —— 收集实验环境信息（报告第 1 项）
# 用法: bash scripts/collect_env.sh
set -euo pipefail

echo "===== lscpu（过滤 Vulnerability）====="
lscpu | grep -v 'Vulnerability'

echo
echo "===== 编译器版本 ====="
gcc --version | head -n 1

echo
echo "===== clang / 毕昇编译器（可选，未安装则忽略）====="
if command -v clang >/dev/null 2>&1; then
    clang --version | head -n 1
else
    echo "clang 未安装（毕昇编译器为可选项）"
fi
