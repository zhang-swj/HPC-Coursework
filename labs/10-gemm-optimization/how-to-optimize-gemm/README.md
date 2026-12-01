# how-to-optimize-gemm

把实验1~9 里零散的 GEMM 代码合并成**一套**框架：每种优化只保留一版源码，
统一接口 `MY_MMult(M,N,K,A,lda,B,ldb,C,ldc)`，统一驱动、构建与画图。

```
how-to-optimize-gemm/
├── kernel/          优化内核（每种优化一份，只实现 MY_MMult，不含 main）
├── multiprocess/    多进程程序（各自带 main，无法共用单核驱动）
├── support/         支持库：统一接口、参考实现、测试驱动
├── build/           构建脚本 Makefile（产物也生成在这里）
├── tools/           批量运行脚本与画图脚本
└── demo/            小规模教学/验证程序（非优化，仅帮助理解存储布局）
```

## kernel/ —— 单核优化内核

所有内核只做一件事：`C += A × B`（行主序，双精度）。由 `support/test_gemm.c` 驱动，
自动完成预热、计时、与参考实现对比误差（相对误差 < 1e-8 记为 PASS）。

| 文件 | 优化方法 | 关键手段 | 来源实验 |
|---|---|---|---|
| MMult_naive.c | 无（基线） | i-j-k 三重循环 | 实验2/9 |
| MMult_unroll8.c | 循环展开 | k 方向 8 路手动展开 | 实验9 任务2 |
| MMult_simd.c | 向量化 | i-k-j 换序 + NEON/AVX 向量 FMA | 实验9 任务2 |
| MMult_block.c | 分块 | C 按 b×b 分块，b 运行时传入 | 实验9 任务3 |
| MMult_pack_simd.c | 综合优化 | 分块 + pack 重排 + 4×8 寄存器微内核 | 实验9 任务4 |
| MMult_openblas.c | 调库对照 | cblas_dgemm（行主序） | 实验2 |
| MMult_pthread.c | 多线程 | pthread 按行划分 + 4×4 寄存器微内核 | 实验4 |
| MMult_openmp.c | 多线程 | `#pragma omp parallel for` 按行并行 | 实验5 |

"编译器优化"不单独占文件：同一份 `MMult_naive.c` 换编译选项即可得到
自动展开版（`-O3 -funroll-loops`）和自动向量化版（`-O3 -ffast-math`）。

## multiprocess/ —— 多进程

| 文件 | 说明 | 来源 |
|---|---|---|
| dgemm_fork.c | fork 父子进程各算一遍 N=2048，用 top 观察 CPU 利用率 | 实验3 |
| dgemm_mpi.c | MPI 按行划分，点对点收发，规模由输入文件决定 | 实验6 |

编译运行（多进程程序不参与单核 Makefile）：

```bash
gcc -O2 -o dfork multiprocess/dgemm_fork.c -lm && ./dfork
mpicc -O2 -o dmpi multiprocess/dgemm_mpi.c && mpirun -np 4 ./dmpi < 输入数据
```

## support/ —— 支持库

| 文件 | 作用 |
|---|---|
| common.h | 统一接口声明、64 字节对齐分配（跨 Windows/Linux 封装） |
| reference.c | 参考实现 ref_gemm，固定 -O2 单独编译，作为所有版本的正确答案 |
| test_gemm.c | 测试驱动：预热 1 次 + 计时 3 次取最优，输出 `M,N,K,block,time_s,gflops,status` |

## build/ —— 构建

在项目根目录执行（`-f` 指定脚本位置，路径都按项目根解析，从哪个目录调用都可以）：

```bash
make -f build/Makefile all            # 构建全部内核 -> build/test_*
make -f build/Makefile run-naive      # 单版本运行，SIZE=n 改规模（默认 512）
make -f build/Makefile run-block      # 分块版（默认 b=32，可传 SIZE）
make -f build/Makefile run-pthread4   # 4 线程
make -f build/Makefile run-openmp     # OpenMP，线程数用 OMP_NUM_THREADS=4 控制
make -f build/Makefile reports        # 生成编译器自动展开/向量化诊断文本
make -f build/Makefile clean
```

`all` 生成的可执行文件：`test_naive_O0`、`test_naive_autounroll`、`test_unroll8`、
`test_naive_autovec`、`test_simd`、`test_block`、`test_pack_simd`、`test_openblas`、
`test_pthread2`、`test_pthread4`、`test_openmp`。

## tools/ —— 批量运行与画图

| 文件 | 作用 |
|---|---|
| run_task2.sh | 五组对比（基线/自动展开/手动展开/自动向量化/手动向量化），默认 N=512 |
| run_task3.sh | 分块大小扫描 b∈{4,8,16,32,64}，规模 128~1024，写 build/task3.csv |
| run_task4.sh | 综合优化规模扫描，写 build/task4.csv |
| plot_gflops.py | 读上面两个 csv 画同一张 GFLOPS 曲线图 -> build/gflops_curves.png |
| collect_env.sh | 收集 lscpu / 编译器版本（报告环境信息用） |

```bash
bash tools/run_task2.sh 512
bash tools/run_task3.sh && bash tools/run_task4.sh
python3 tools/plot_gflops.py        # 需要 matplotlib
```

## demo/ —— 教学与验证（不是优化）

| 文件 | 作用 |
|---|---|
| dgemm_3x3.c | 3×3×2 手算版，打印 A、B、C 验证行主序下标关系 |
| cblas_colmajor.c | cblas_dgemm 列主序调用演示，对照行/列主序差异 |
| rowmajor_layout.c | 打印数组元素地址，直观验证行主序存储连续 |
| python_dgemm.py | 纯 Python 三重循环 vs numpy.dot（实验2 的 Python 对照组数据） |

## 相对原始代码做的合并

- 原实验2/4/5 的 flame 风格框架（`defs.h` + `test_MMult.c` + `util.c` + `REF_MMult.c`
  + `plotFlops.py`）与实验9 的新框架合并，只保留新框架一套；`MMult_openblas.c`、
  `MMult_openmp.c`、`MMult_pthread.c` 三个内核改写成 `const double *` 新接口，
  其余内核代码未改动。
- 删除纯重复项：`MMult_naive_marker.c`（naive + 打印文件名）、`dgemm_openblas_timing.c`、
  `dgemm_naive_vs_openblas.c`、`dgemm_perf_baseline_512.c`（均被 kernel + 驱动的
  计时/误差校验功能覆盖）、两份 Python 脚本合并为一份、两份参考实现合并为一份。
- 实验7（cpufp/HPL）无自研 GEMM 源码，未收录；实验10 的 GPU GEMM 尚待添加。
