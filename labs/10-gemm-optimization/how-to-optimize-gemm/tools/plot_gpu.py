#!/usr/bin/env python3
"""plot_gpu.py —— 实验十必选：GPU 实验结果画图（在本地 Windows 上运行）

左图：双精度（框架口径，端到端含 PCIe 拷贝）——CPU vs GPU naive vs GPU cuBLAS
右图：单精度（数据常驻显存，纯 kernel 时间）——同一台机器的三种实现

用法： C:\\Users\\64164\\anaconda3\\python.exe tools\\plot_gpu.py
输出： build/gpu_compare.png
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")


def load_driver_csv(name):
    """读框架口径的 CSV（表头 M,N,K,block,time_s,gflops,status）"""
    path = os.path.join(BUILD, name)
    pts = {}
    if not os.path.exists(path):
        print(f"缺文件: {path}", file=sys.stderr)
        return pts
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() not in ("PASS", "SKIPVERIFY"):
                continue
            pts[int(row["N"])] = float(row["gflops"])
    return pts


def load_fp32_csv():
    """读 fp32_demo 的 CSV（表头 impl,N,gflops）"""
    path = os.path.join(BUILD, "gpu_fp32.csv")
    out = {}
    if not os.path.exists(path):
        print(f"缺文件: {path}", file=sys.stderr)
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["impl"], {})[int(row["N"])] = float(row["gflops"])
    return out


def draw(ax, series, title):
    for label, pts in series:
        if not pts:
            continue
        ns = sorted(pts)
        ax.plot(ns, [pts[n] for n in ns], marker="o", label=label)
    ax.set_xlabel("Matrix size N (=M=K)")
    ax.set_ylabel("GFLOPS")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()


def main():
    fp64 = [
        ("CPU OpenBLAS", load_driver_csv("gpu_fp64_cpu.csv")),
        ("GPU naive", load_driver_csv("gpu_fp64_naive.csv")),
        ("GPU cuBLAS", load_driver_csv("gpu_fp64_cublas.csv")),
    ]
    f32 = load_fp32_csv()
    fp32 = [
        ("CPU OpenBLAS", f32.get("cpu_openblas", {})),
        ("GPU naive", f32.get("gpu_naive", {})),
        ("GPU cuBLAS", f32.get("gpu_cublas", {})),
    ]

    if not any(p for _, p in fp64) and not any(p for _, p in fp32):
        print("没有数据，请先在 WSL 里运行 bash tools/run_gpu.sh", file=sys.stderr)
        sys.exit(1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    draw(axes[0], fp64, "FP64 (double) - end-to-end incl. PCIe copy")
    draw(axes[1], fp32, "FP32 (float) - kernel only")
    fig.tight_layout()
    out = os.path.join(BUILD, "gpu_compare.png")
    plt.savefig(out, dpi=150)
    print("已生成:", out)


if __name__ == "__main__":
    main()
