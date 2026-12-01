#!/usr/bin/env python3
"""plot_compare1.py —— 实验十对比一画图（在本地 Windows 上运行）

读取 build/compare1_openblas.csv 与 build/compare1_kml.csv，
把两条 gflops 曲线画在同一张图上。

用法:  python tools/plot_compare1.py
输出:  build/compare1_gflops.png
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")


def load_csv(path):
    """返回 {N: gflops}，跳过校验未通过的行（SKIPVERIFY 视为有效数据）"""
    pts = {}
    if not os.path.exists(path):
        print(f"警告: 未找到 {path}", file=sys.stderr)
        return pts
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() not in ("PASS", "SKIPVERIFY"):
                print(f"警告: {path} 中 N={row['N']} 校验未通过，已跳过",
                      file=sys.stderr)
                continue
            pts[int(row["N"])] = float(row["gflops"])
    return pts


def main():
    data = [
        ("OpenBLAS", load_csv(os.path.join(BUILD, "compare1_openblas.csv"))),
        ("KML_BLAS", load_csv(os.path.join(BUILD, "compare1_kml.csv"))),
    ]
    if not any(pts for _, pts in data):
        print("没有可画的数据，请先在服务器上运行 bash tools/run_compare1.sh",
              file=sys.stderr)
        sys.exit(1)

    plt.figure(figsize=(9, 6))
    for label, pts in data:
        if not pts:
            continue
        ns = sorted(pts)
        plt.plot(ns, [pts[n] for n in ns], marker="o", label=label)

    plt.xlabel("Matrix size N (=M=K)")
    plt.ylabel("GFLOPS")
    plt.title("KML_BLAS vs OpenBLAS (dgemm, Kunpeng ECS)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out = os.path.join(BUILD, "compare1_gflops.png")
    plt.savefig(out, dpi=150)
    print("已生成:", out)


if __name__ == "__main__":
    main()
