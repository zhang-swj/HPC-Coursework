#!/usr/bin/env python3
"""plot_gflops.py —— 任务3/4 画图

把分块实验（build/task3.csv）与综合优化（build/task4.csv）的
GFLOPS 曲线画在同一张图上（实验报告第 3、4 项要求画在一张图上）。

用法:
    python3 scripts/plot_gflops.py
输出:
    build/gflops_curves.png

若服务器缺少 matplotlib，可把 build/task3.csv、build/task4.csv
拷回本地后运行本脚本（需 pip install matplotlib）。
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt


def load_csv(path):
    """返回 {label: {N: gflops}}，跳过校验未通过的行"""
    curves = {}
    if not os.path.exists(path):
        return curves
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() != "PASS":
                print(f"警告: {path} 中 N={row['N']} 校验未通过，已跳过",
                      file=sys.stderr)
                continue
            n = int(row["N"])
            gflops = float(row["gflops"])
            if row["block"] and int(row["block"]) > 0:
                label = f"blocking b={row['block']}"
            else:
                label = "final (block+pack+vector)"
            curves.setdefault(label, {})[n] = gflops
    return curves


def label_key(item):
    """排序：分块曲线按 b 从小到大，综合优化曲线放最后"""
    label = item[0]
    if "b=" in label:
        return (0, int(label.split("b=")[1]))
    return (1, 0)


def main():
    data = {}
    for path in ("build/task3.csv", "build/task4.csv"):
        data.update(load_csv(path))

    if not data:
        print("未找到数据文件，请先运行 make run-task3 / make run-task4",
              file=sys.stderr)
        sys.exit(1)

    plt.figure(figsize=(9, 6))
    for label, points in sorted(data.items(), key=label_key):
        ns = sorted(points)
        plt.plot(ns, [points[n] for n in ns], marker="o", label=label)

    plt.xlabel("Matrix size N (=M=K)")
    plt.ylabel("GFLOPS")
    plt.title("GEMM single-core optimization (lab9)")
    plt.legend(fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("build/gflops_curves.png", dpi=150)
    print("已生成: build/gflops_curves.png")


if __name__ == "__main__":
    main()
