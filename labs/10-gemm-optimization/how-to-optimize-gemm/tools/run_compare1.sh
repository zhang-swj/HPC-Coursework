#!/usr/bin/env bash
# run_compare1.sh —— 实验十对比一：OpenBLAS vs KML_BLAS 的 dgemm gflops 扫描
#
# 同一框架、同一驱动（test_gemm.c），唯一变量是数学库；两边都用 THREADS 个线程。
# 产出: build/compare1_openblas.csv 与 build/compare1_kml.csv
#       每行: M,N,K,block,time_s,gflops,status（首行为表头）
#
# 用法:  bash tools/run_compare1.sh                       # 默认 4 线程，512~8192
# 可选:  THREADS=1 SIZES="512 1024" bash tools/run_compare1.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
THREADS="${THREADS:-4}"
SIZES="${SIZES:-512 1024 2048 4096 8192}"
KML_LIB_DEFAULT="/opt/HPCKit/latest/kml/bisheng/lib/neon/kblas/multi"

# KML 动态库运行期路径（动态链接器不递归找子目录，必须指到 .so 所在那一层）
export LD_LIBRARY_PATH="${KML_LIB_DEFAULT}:${LD_LIBRARY_PATH-}"

# 先编译两版测试程序（KML 路径是绝对路径，编译期不需要加载 module）
make -C "$ROOT" -f build/Makefile openblas kml || exit 1

# 每次运行覆盖写，保证 CSV 干净（首行表头 + 数据行）
echo "M,N,K,block,time_s,gflops,status" > "$BUILD/compare1_openblas.csv"
echo "M,N,K,block,time_s,gflops,status" > "$BUILD/compare1_kml.csv"

for N in $SIZES; do
    # N>4096 时参考实现（三重循环）要算十几分钟，跳过校验省时（正确性已在小规模 PASS）
    if [ "$N" -gt 4096 ]; then VF="NOVERIFY=1"; else VF=""; fi

    echo "== N=$N OpenBLAS (${THREADS} 线程) ${VF}" >&2
    env $VF OPENBLAS_NUM_THREADS="$THREADS" \
        "$BUILD/test_openblas" "$N" "$N" "$N" >> "$BUILD/compare1_openblas.csv"

    echo "== N=$N KML_BLAS (${THREADS} 线程) ${VF}" >&2
    env $VF KML_BLAS_THREAD_TYPE=PTHREAD BLAS_NUM_THREADS="$THREADS" \
        "$BUILD/test_kml" "$N" "$N" "$N" >> "$BUILD/compare1_kml.csv"
done

echo "完成: $BUILD/compare1_openblas.csv  $BUILD/compare1_kml.csv" >&2
cat "$BUILD/compare1_openblas.csv" "$BUILD/compare1_kml.csv"
