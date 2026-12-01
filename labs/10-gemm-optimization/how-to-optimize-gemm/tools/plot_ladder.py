#!/usr/bin/env python3
"""plot_ladder.py —— 实验十必选：GPU 实现的"优化阶梯"单图

一张图里放 how-to-optimize-gemm 的全部实现（FP64），横轴矩阵规模、纵轴 GFLOPS。
  实线 = N<=2048（所有版本都测到了这一段，可横向比较）
  虚线 = N>2048 的延伸（只有 OpenBLAS 和两个 GPU 版本跑得起）

数据来源（依次在 build/、结果数据/ 里找）：
  ladder_cpu.csv      7 个 CPU 优化版本（tools/run_ladder.sh 产出）
  gpu_fp64_cpu.csv    CPU OpenBLAS 基线
  gpu_fp64_naive.csv  GPU 朴素内核
  gpu_fp64_cublas.csv GPU cuBLAS

用法： C:\\Users\\64164\\anaconda3\\python.exe tools\\plot_ladder.py
输出： build/ladder_gflops.png
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
DATA = os.path.join(os.path.dirname(ROOT), "结果数据")

SPLIT = 2048  # 实线/虚线分界规模

# CPU 优化阶梯：版本名 -> (图例文字, 颜色, 标记)
# 用高对比配色 + 不同标记形状，让左下角几条相近的曲线也能分开
LADDER = [
    ("naive_O0", "naive (-O0)", "#4d4d4d", "o"),
    ("naive_autounroll", "naive + gcc auto-unroll", "#8c564b", ">"),
    ("naive_autovec", "naive + gcc auto-vectorize", "#e377c2", "^"),
    ("unroll8", "manual unroll x8", "#9467bd", "v"),
    ("simd", "manual SIMD", "#17becf", "D"),
    ("block32", "blocking (b=32)", "#2ca02c", "P"),
    ("pack_simd", "blocking + pack + SIMD", "#ff7f0e", "X"),
]


def find(name):
    """在 build/ 与 结果数据/ 两处查找数据文件"""
    for d in (BUILD, DATA):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    print(f"警告: 找不到 {name}", file=sys.stderr)
    return None


def load_variant_csv():
    """ladder_cpu.csv: variant,N,gflops"""
    out = {}
    p = find("ladder_cpu.csv")
    if not p:
        return out
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["variant"], {})[int(row["N"])] = float(row["gflops"])
    return out


def load_driver_csv(name):
    """框架驱动输出: M,N,K,block,time_s,gflops,status"""
    pts = {}
    p = find(name)
    if not p:
        return pts
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() not in ("PASS", "SKIPVERIFY"):
                continue
            pts[int(row["N"])] = float(row["gflops"])
    return pts


def draw_split(ax, pts, label, color, marker, lw, ms=6):
    """N<=SPLIT 画实线，N>=SPLIT 画虚线（共用分界点，线条连续）"""
    if not pts:
        return
    ns = sorted(pts)
    lo = [n for n in ns if n <= SPLIT]
    hi = [n for n in ns if n >= SPLIT]
    ys = [pts[n] for n in ns]
    if lo:
        ax.plot(lo, [pts[n] for n in lo], "-", marker=marker, color=color,
                lw=lw, ms=ms, label=label)
    if len(hi) > 1:
        ax.plot(hi, [pts[n] for n in hi], "--", marker=marker, color=color,
                lw=lw, ms=ms, alpha=0.7)


def main():
    ladder = load_variant_csv()
    openblas = load_driver_csv("gpu_fp64_cpu.csv")
    gpu_naive = load_driver_csv("gpu_fp64_naive.csv")
    gpu_cublas = load_driver_csv("gpu_fp64_cublas.csv")

    fig, ax = plt.subplots(figsize=(11, 7))

    # 7 个 CPU 优化版本：高对比配色 + 不同标记，避免左下角曲线糊成一团
    for key, label, color, marker in LADDER:
        draw_split(ax, ladder.get(key, {}), label, color, marker, 1.5, ms=5.5)

    # 三个参照实现：加粗、区分标记
    draw_split(ax, openblas, "OpenBLAS (8 threads)", "black", "s", 2.6, ms=8)
    draw_split(ax, gpu_naive, "GPU naive (CUDA)", "#1f77b4", "<", 2.2, ms=8)
    draw_split(ax, gpu_cublas, "GPU cuBLAS", "#d62728", "*", 2.6, ms=12)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([256, 512, 1024, 2048, 4096, 8192])
    ax.set_xticklabels(["256", "512", "1024", "2048", "4096", "8192"])
    ax.set_ylim(0.22, 600)  # 下方留白，避免最慢的点压在轴线上
    ax.minorticks_off()
    ax.set_xlabel("Matrix size N (=M=K)")
    ax.set_ylabel("GFLOPS (FP64 / double)")
    ax.set_title("GEMM optimization ladder: from naive to cuBLAS (RTX 4060 Laptop + i7-13650HX)")
    ax.grid(True, which="major", ls="--", alpha=0.35)
    ax.grid(True, which="minor", ls=":", alpha=0.2)

    # 说明实线/虚线的含义，避免误读
    ax.annotate(f"solid: measured for all versions (N <= {SPLIT})\n"
                f"dashed: OPENBLAS/GPU only (N > {SPLIT})",
                xy=(0.02, 0.03), xycoords="axes fraction",
                fontsize=8, color="#555555", va="bottom")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9,
               frameon=True, framealpha=0.95)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.26)

    out = os.path.join(BUILD, "ladder_gflops.png")
    plt.savefig(out, dpi=150)
    print("已生成:", out)


if __name__ == "__main__":
    main()
