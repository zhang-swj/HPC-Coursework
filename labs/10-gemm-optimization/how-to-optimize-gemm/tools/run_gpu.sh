#!/usr/bin/env bash
# run_gpu.sh —— 实验十必选：矩阵乘法 GPU 实现的数据采集
#
# 产出（全部在 build/ 下，均为 CSV）：
#   gpu_fp64_cpu.csv     CPU OpenBLAS，双精度（对照组）
#   gpu_fp64_naive.csv   GPU 朴素内核，双精度
#   gpu_fp64_cublas.csv  GPU cuBLAS，双精度
#   gpu_fp32.csv         单精度：CPU OpenBLAS / GPU naive / GPU cuBLAS
#
# 用法： bash tools/run_gpu.sh
# 可调： CPU_THREADS=8 NAIVE_SIZES="..." BIG_SIZES="..." bash tools/run_gpu.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"

CPU_THREADS="${CPU_THREADS:-8}"                       # CPU 对照组线程数
NAIVE_SIZES="${NAIVE_SIZES:-256 512 1024 2048 4096}"  # 朴素内核规模（太大太慢）
BIG_SIZES="${BIG_SIZES:-512 1024 2048 4096 8192}"     # 两个库实现的规模
VERIFY_MAX="${VERIFY_MAX:-1024}"                      # 不超过此规模才做正确性校验

HDR="M,N,K,block,time_s,gflops,status"

echo "== 编译 ==" >&2
make -C "$ROOT" -f build/Makefile openblas gpu-naive gpu-cublas fp32 >&2 || exit 1

# 参考实现是 CPU 三重循环，N 一大就要算几分钟，所以大矩阵跳过校验。
# 正确性已在 N<=VERIFY_MAX 用 PASS 证明过。
vf() { if [ "$1" -gt "$VERIFY_MAX" ]; then echo "NOVERIFY=1"; fi; }

echo "$HDR" > "$BUILD/gpu_fp64_cpu.csv"
for N in $BIG_SIZES; do
    echo "== FP64 CPU OpenBLAS N=$N (${CPU_THREADS} 线程)" >&2
    env $(vf "$N") OPENBLAS_NUM_THREADS="$CPU_THREADS" \
        "$BUILD/test_openblas" "$N" "$N" "$N" >> "$BUILD/gpu_fp64_cpu.csv"
done

echo "$HDR" > "$BUILD/gpu_fp64_cublas.csv"
for N in $BIG_SIZES; do
    echo "== FP64 GPU cuBLAS N=$N" >&2
    env $(vf "$N") "$BUILD/test_gpu_cublas" "$N" "$N" "$N" >> "$BUILD/gpu_fp64_cublas.csv"
done

echo "$HDR" > "$BUILD/gpu_fp64_naive.csv"
for N in $NAIVE_SIZES; do
    echo "== FP64 GPU naive N=$N" >&2
    env $(vf "$N") "$BUILD/test_gpu_naive" "$N" "$N" "$N" >> "$BUILD/gpu_fp64_naive.csv"
done

echo "== FP32 三种实现 ==" >&2
OPENBLAS_NUM_THREADS="$CPU_THREADS" "$BUILD/fp32_demo" $BIG_SIZES > "$BUILD/gpu_fp32.csv"

echo "" >&2
echo "==== 双精度（FP64）===="
cat "$BUILD/gpu_fp64_cpu.csv" "$BUILD/gpu_fp64_cublas.csv" "$BUILD/gpu_fp64_naive.csv"
echo ""
echo "==== 单精度（FP32）===="
cat "$BUILD/gpu_fp32.csv"
