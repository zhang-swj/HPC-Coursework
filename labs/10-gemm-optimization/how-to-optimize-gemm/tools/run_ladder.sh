#!/usr/bin/env bash
# run_ladder.sh —— 采集 how-to-optimize-gemm 全部 CPU 优化版本的数据（实验十必选·优化阶梯图）
#
# GPU 三个版本的数据已另行采集（gpu_fp64_*.csv），本脚本只补 CPU 侧 7 个版本。
# 产出：build/ladder_cpu.csv，列：variant,N,gflops
#
# 自适应策略：若某规模单次耗时超过 TIME_CAP 秒（默认 15），就不再往更大规模跑，
# 避免朴素实现在 4096 上白烧几分钟。所以各版本曲线右端点可能不同。
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
OUT="$BUILD/ladder_cpu.csv"
TIME_CAP="${TIME_CAP:-15}"                # 单次调用耗时上限（秒）
SIZES="${SIZES:-256 512 1024}"            # 规模序列，超出耗时上限自动截断
GEMM_REPS="${GEMM_REPS:-1}"               # 计时次数（慢内核 1 次足够，省 4 倍机时）

# 版本名|可执行文件|额外参数（block 版需要分块大小）
VARIANTS=(
  "naive_O0|test_naive_O0|"
  "naive_autounroll|test_naive_autounroll|"
  "naive_autovec|test_naive_autovec|"
  "unroll8|test_unroll8|"
  "simd|test_simd|"
  "block32|test_block|32"
  "pack_simd|test_pack_simd|"
)

# 先确保全部编好
make -C "$ROOT" -f build/Makefile all >/dev/null 2>&1 || {
    echo "编译失败，请先运行 make -f build/Makefile all" >&2
    exit 1
}

echo "variant,N,gflops" > "$OUT"

for entry in "${VARIANTS[@]}"; do
    name="${entry%%|*}"
    rest="${entry#*|}"
    bin="${rest%%|*}"
    extra="${rest#*|}"

    for N in $SIZES; do
        # 规模大于 1024 时跳过参考解校验（正确性已在小规模证明，省机时）
        if [ "$N" -gt 1024 ]; then VF="NOVERIFY=1"; else VF=""; fi

        line=$(env $VF GEMM_REPS="$GEMM_REPS" "$BUILD/$bin" "$N" "$N" "$N" $extra 2>/dev/null | tail -1)
        [ -z "$line" ] && { echo "  !! $name N=$N 无输出" >&2; break; }

        gflops=$(echo "$line" | cut -d, -f6)
        t=$(echo "$line" | cut -d, -f5)
        echo "$name,$N,$gflops" >> "$OUT"
        printf "  %-18s N=%-5s %8s GFLOPS  (%.3fs)\n" "$name" "$N" "$gflops" "$t" >&2

        # 太慢就到此为止，不跑更大的规模
        if awk -v t="$t" -v cap="$TIME_CAP" 'BEGIN{exit !(t > cap)}'; then
            echo "  -- $name 已达耗时上限，停止增大规模" >&2
            break
        fi
    done
done

echo "" >&2
echo "写入: $OUT" >&2
cat "$OUT"
