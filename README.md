# 高性能计算应用实践 · 课程实验整理

哈尔滨工业大学（深圳）《高性能计算应用实践》（2026 秋）课程实验的代码与报告。

整理主线：**编译器能给多少 → 单核怎么写才快 → 多线程 / 多进程 / GPU 如何继续榨性能**，
每一步都保留可编译的源码、统一的计时与误差校验、以及实测数据。

## 实验一览

| # | 实验 | 关键结果 | 目录 |
|---|------|----------|------|
| 02 | 编译器优化 | 同一份 naive C 代码从 `-O0` 到 `-O3`：0.93 → 3.58 GFLOPS；OpenBLAS 45.8 | [02](labs/02-compiler-optimization) |
| 03 | 多进程（fork） | 两进程各自算一遍：(user+sys)/real = **2.00**，CPU 各占满 100% | [03](labs/03-multiprocess) |
| 04 | 多线程（pthread） | 2/4 线程：6.93 / 10.16 GFLOPS（N=256） | [04](labs/04-multithread) |
| 05 | OpenMP | 2/4 线程：1.71 / 3.30 GFLOPS（N=256，小规模下并行开销占主导） | [05](labs/05-openmp) |
| 06 | MPI | 按行划分 + 点对点收发的 DGEMM | [06](labs/06-mpi) |
| 07 | 浮点性能测试 | cpufp 实测 72.98 GFLOPS（4 线程）；HPL 240.81 GFLOPS = **64.9%** 理论峰值 | [07](labs/07-floating-point-performance) |
| 09 | 单核 GEMM 优化 | 循环展开 / 向量化 / 分块逐级对比，综合优化 0.77 → **20.52 GFLOPS** | [09](labs/09-single-core-gemm) |
| 10 | GPU 矩阵乘 + 优化框架 | cuBLAS 单精度 **8579 GFLOPS**（N=8192）；把 02–09 的代码合并成一套可复现框架 | [10](labs/10-gemm-optimization) |

实验 01（Linux/C 环境熟悉）与 08（perf 性能分析）未收录：前者无自研内容，后者因虚拟机未透传
ARM PMU，perf 事件无法采集，只留下失败的记录。

## 核心结果：单核 GEMM 优化阶梯

N=512、行主序、双精度，所有版本共用同一驱动（预热 + 取 3 次最优 + 与参考实现比相对误差）：

| 版本 | 手段 | GFLOPS |
|------|------|-------:|
| naive (`-O0`) | i-j-k 三重循环 | 0.62 |
| 编译器自动展开 (`-O3 -funroll-loops`) | 换个编译选项 | 0.93 |
| 编译器自动向量化 (`-O3 -ffast-math`) | 换个编译选项 | 0.96 |
| 手动 8 路展开 | k 方向展开 | 0.96 |
| 手动向量化（NEON FMA） | i-k-j 换序 + 向量寄存器 | 16.80 |
| C 分块（b=32） | 只分块 | 0.90 |
| 综合优化 | 分块 + pack 重排 + 4×8 寄存器微内核 | **53.84** |

![优化阶梯](labs/10-gemm-optimization/results/ladder_gflops.png)

结论很直接：**只靠编译器和单独的分块几乎没用**（±10% 级别，甚至更慢），
真正起作用的是"换序让访存连续、向量化吃满 SIMD、pack 让内核读连续、分块让数据留在 L1"这一整套。

## 核心结果：并行与 GPU

- **多进程**：fork 出的父子进程各算一遍 DGEMM，`(user+sys)/real ≈ 2.00`，说明两个核真正同时在算。
- **多线程**：pthread 4 线程 10.16 GFLOPS，OpenMP 4 线程 3.30 GFLOPS（N=256 时线程创建/同步开销压住了收益，
  规模增大后差距缩小）。
- **系统峰值**：cpufp 实测单核双精度 FMA 峰值 72.98 GFLOPS（4 线程），与"2.9 GHz × 2 次 FMA × 256 bit/64"的
  理论估算同量级；HPL（N=20000, NB=192, P×Q=2×4）跑到 240.81 GFLOPS，达 8 核理论峰值的 64.9%。
- **GPU**（RTX 4060 Laptop, sm_89, 8 GB）：单精度 cuBLAS 在 N=8192 时 8579 GFLOPS，朴素内核只有 875 GFLOPS，
  8 线程 CPU 的 OpenBLAS 是 684 GFLOPS；双精度则是另一幅景象——cuBLAS 只跑到 202 GFLOPS，
  **低于 CPU OpenBLAS 的 337 GFLOPS**，因为消费级卡 FP64 单元只有 FP32 的 1/64。
  这是硬件规格决定的，不是实现问题。

## 目录结构

```
labs/
├── 02-compiler-optimization/       报告（Python / C 各优化级别 / OpenBLAS 对比）
├── 03-multiprocess/                报告（fork + top/time 观测）
├── 04-multithread/                 报告（pthread 分块 GEMM）
├── 05-openmp/                      报告（OpenMP 版本 + 框架问题分析）
├── 06-mpi/                         dgemm.c（MPI 按行划分）
├── 07-floating-point-performance/  报告 + HPL.dat（调参后配置）
├── 09-single-core-gemm/            报告 + src/ + Makefile + scripts/ + test/
└── 10-gemm-optimization/
    ├── report.pdf
    ├── how-to-optimize-gemm/       统一框架：8 个 CPU 内核 + 2 个 GPU 内核 + 构建/画图脚本
    └── results/                    实测 CSV、环境信息、阶梯图、HPL 日志
```

`labs/10-gemm-optimization/how-to-optimize-gemm` 是把 02–09 的零散代码合并后的**唯一一套**框架：
所有内核实现同一接口 `MY_MMult(M,N,K,A,lda,B,ldb,C,ldc)`，由同一个驱动计时和校验，
所以上表的数字彼此可比。

## 如何运行

实验 09（单核优化，x86 与 aarch64 都能编）：

```bash
cd labs/09-single-core-gemm
make help                     # 查看全部目标
make task2 && make run-task2  # 五个版本对比，默认 N=512，SIZE=1024 可改
make run-task3                # 分块大小扫描 -> build/task3.csv
make run-task4                # 综合优化 -> build/task4.csv
```

实验 10（统一框架，CPU 部分）：

```bash
cd labs/10-gemm-optimization/how-to-optimize-gemm
make -f build/Makefile all        # 构建全部 CPU 内核
make -f build/Makefile run-naive  # 单版本运行，SIZE=n 改规模
make -f build/Makefile run-pthread4
```

GPU 部分需要 CUDA 工具链（`nvcc` + cuBLAS），`bash tools/run_gpu.sh` 生成 `results/` 中对应的 CSV。

实验 06（MPI，输入格式为上三角给出的 `data1: N*N` + `A={...}` + `B={...}`）：

```bash
cd labs/06-mpi
mpicc -O2 -o dgemm dgemm.c && mpirun -np 4 ./dgemm < input_2x2.txt
```

## 实验环境

| 项目 | 配置 |
|------|------|
| CPU | 华为云鲲鹏 920（aarch64），4 vCPU / 2 物理核，2.9 GHz，L3 32 MB |
| 系统 | openEuler 22.03 LTS，内核 5.10 |
| 编译器 | gcc 10.3.1，毕昇 clang 19.1.7 |
| 数学库 / MPI | OpenBLAS 0.3.18，OpenMPI 2.1.1 |
| GPU | RTX 4060 Laptop（Ada, sm_89, 24 SM, 8 GB），WSL2 + CUDA |

## 说明

- 报告中的实测数据均来自上述云服务器与本地 GPU 的真实运行结果，原始输出见各实验的 `results/`。
- 部分代码在 AI 辅助下完成，报告中的分析、结论与调参判断由本人完成。
- 课程提供的实验指导书、云服务器配置表等教学材料未一并收录。
