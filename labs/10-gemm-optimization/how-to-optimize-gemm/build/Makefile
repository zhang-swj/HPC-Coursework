# Makefile —— how-to-optimize-gemm 统一构建脚本
#
# 所有内核在 kernel/，统一实现 MY_MMult 接口；驱动为 support/test_gemm.c。
# 用法（在项目根目录）：make -f build/Makefile <目标>
#
#   make all            构建全部内核（build/ 下生成 test_* 可执行文件）
#   make run-naive      基线（-O0）
#   make run-unroll8    手动 8 路展开
#   make run-simd       手动向量化
#   make run-block      分块（b 由运行参数指定：2 4 8 16 32 64 ...）
#   make run-pack       分块 + pack + SIMD 综合
#   make run-openblas   调 OpenBLAS
#   make run-kml        调 KML_BLAS（实验10，需 HPCKit）
#   make run-gpu-naive  GPU 朴素实现（实验10 必选，需 nvcc）
#   make run-gpu-cublas GPU cuBLAS 实现（实验10 必选，需 nvcc）
#   make run-pthread2   2 线程 / make run-pthread4 4 线程
#   make run-openmp     OpenMP（OMP_NUM_THREADS=4 make run-openmp）
#   make run-task2/3/4  批量对比脚本（tools/ 下）
#   make reports        生成编译器自动优化报告（-O3 展开/向量化诊断）
#   make clean          删除 build 下产物

ROOT   := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))..)
KERNEL := $(ROOT)/kernel
SUPPORT:= $(ROOT)/support
TOOLS  := $(ROOT)/tools
BUILD  := $(ROOT)/build

# 架构：鲲鹏(aarch64) 用 -mcpu=native，x86_64 用 -march=native -mfma
UNAME := $(shell uname -m)
ifeq ($(UNAME),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native -mfma
endif

CC     ?= gcc
WARN   := -Wall -Wextra
# 手动优化版本统一 -O2 并关闭自动向量化，隔离编译器自动优化的干扰
MANUAL := -O2 -fno-tree-vectorize
LIBS   := -lm
SIZE   ?= 512

.PHONY: all naive unroll8 simd block pack openblas kml gpu-naive gpu-cublas fp32 \
        run-naive run-unroll8 run-simd run-block run-pack run-openblas run-kml \
        run-gpu-naive run-gpu-cublas run-fp32 \
        run-pthread2 run-pthread4 run-openmp run-task2 run-task3 run-task4 \
        reports help clean

all: naive naive-autounroll unroll8 naive-autovec simd block pack openblas pthread2 pthread4 openmp

# ---- 参考实现：固定 -O2 单独编译，所有测试程序共用同一基准答案 ----
$(BUILD)/reference.o: $(SUPPORT)/reference.c $(SUPPORT)/common.h
	$(CC) -O2 $(WARN) -I$(SUPPORT) -c $< -o $@

DEPS := $(SUPPORT)/test_gemm.c $(BUILD)/reference.o

# ---- 基线：-O0，不加架构选项，保证基线纯净 ----
naive: $(BUILD)/test_naive_O0
$(BUILD)/test_naive_O0: $(DEPS) $(KERNEL)/MMult_naive.c $(SUPPORT)/common.h
	$(CC) -O0 $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_naive.c -o $@ $(LIBS)

# ---- 编译器自动展开（同一份 naive，靠编译选项）----
naive-autounroll: $(BUILD)/test_naive_autounroll
$(BUILD)/test_naive_autounroll: $(DEPS) $(KERNEL)/MMult_naive.c $(SUPPORT)/common.h
	$(CC) -O3 -funroll-loops $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_naive.c -o $@ $(LIBS)

# ---- 编译器自动向量化（同一份 naive，-ffast-math 放开向量化）----
naive-autovec: $(BUILD)/test_naive_autovec
$(BUILD)/test_naive_autovec: $(DEPS) $(KERNEL)/MMult_naive.c $(SUPPORT)/common.h
	$(CC) -O3 -ffast-math $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_naive.c -o $@ $(LIBS)

# ---- 手动优化内核 ----
unroll8: $(BUILD)/test_unroll8
$(BUILD)/test_unroll8: $(DEPS) $(KERNEL)/MMult_unroll8.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_unroll8.c -o $@ $(LIBS)

simd: $(BUILD)/test_simd
$(BUILD)/test_simd: $(DEPS) $(KERNEL)/MMult_simd.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_simd.c -o $@ $(LIBS)

block: $(BUILD)/test_block
$(BUILD)/test_block: $(DEPS) $(KERNEL)/MMult_block.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_block.c -o $@ $(LIBS)

pack: $(BUILD)/test_pack_simd
$(BUILD)/test_pack_simd: $(DEPS) $(KERNEL)/MMult_pack_simd.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_pack_simd.c -o $@ $(LIBS)

# ---- 库对照 ----
openblas: $(BUILD)/test_openblas
$(BUILD)/test_openblas: $(DEPS) $(KERNEL)/MMult_openblas.c $(SUPPORT)/common.h
	$(CC) -O2 $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_openblas.c -o $@ -lopenblas $(LIBS)

# ---- KML 对照（实验10：华为鲲鹏数学库，需先安装 HPCKit）----
# 版本选择对应"指令集/线程模型"二维表，路径可在 make 命令行覆盖，例如：
#   make kml KML_ROOT=/opt/HPCKit/latest/kml/bisheng KML_VARIANT=neon/kblas/nolocking
KML_ROOT    ?= /opt/HPCKit/latest/kml/bisheng
KML_VARIANT ?= neon/kblas/multi
kml: $(BUILD)/test_kml
$(BUILD)/test_kml: $(DEPS) $(KERNEL)/MMult_kml.c $(SUPPORT)/common.h
	$(CC) -O2 $(WARN) -I$(SUPPORT) -I$(KML_ROOT)/include $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_kml.c -o $@ \
	      -L$(KML_ROOT)/lib/$(KML_VARIANT) -lkblas $(LIBS)

# ---- GPU 实现（实验10 必选：需在 WSL/Ubuntu 里装好 CUDA Toolkit）----
# RTX 4060 Laptop 是 Ada 架构，计算能力 8.9；换了显卡就改 CUDA_ARCH
NVCC      ?= nvcc
CUDA_ARCH ?= -arch=sm_89

# test_gemm.c 先用 gcc 编成 .o，再交给 nvcc 链接（这样 C 语言特性不受 nvcc 影响）
$(BUILD)/test_gemm_host.o: $(SUPPORT)/test_gemm.c $(SUPPORT)/common.h
	$(CC) -O2 $(WARN) -I$(SUPPORT) -c $< -o $@

GPU_OBJS := $(BUILD)/test_gemm_host.o $(BUILD)/reference.o

gpu-naive: $(BUILD)/test_gpu_naive
$(BUILD)/test_gpu_naive: $(GPU_OBJS) $(KERNEL)/MMult_gpu_naive.cu $(SUPPORT)/common.h
	$(NVCC) -O3 $(CUDA_ARCH) -I$(SUPPORT) $(GPU_OBJS) $(KERNEL)/MMult_gpu_naive.cu -o $@

gpu-cublas: $(BUILD)/test_gpu_cublas
$(BUILD)/test_gpu_cublas: $(GPU_OBJS) $(KERNEL)/MMult_gpu_cublas.cu $(SUPPORT)/common.h
	$(NVCC) -O3 $(CUDA_ARCH) -I$(SUPPORT) $(GPU_OBJS) $(KERNEL)/MMult_gpu_cublas.cu -o $@ -lcublas

# 单精度演示程序（自带 main，不走 test_gemm 驱动）
fp32: $(BUILD)/fp32_demo
$(BUILD)/fp32_demo: $(TOOLS)/fp32_demo.cu
	$(NVCC) -O3 $(CUDA_ARCH) $< -o $@ -lcublas -lopenblas

# ---- 多线程 ----
pthread2: $(BUILD)/test_pthread2
$(BUILD)/test_pthread2: $(DEPS) $(KERNEL)/MMult_pthread.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) -DTHREAD_NUM=2 $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_pthread.c -o $@ -pthread $(LIBS)

pthread4: $(BUILD)/test_pthread4
$(BUILD)/test_pthread4: $(DEPS) $(KERNEL)/MMult_pthread.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) -DTHREAD_NUM=4 $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_pthread.c -o $@ -pthread $(LIBS)

openmp: $(BUILD)/test_openmp
$(BUILD)/test_openmp: $(DEPS) $(KERNEL)/MMult_openmp.c $(SUPPORT)/common.h
	$(CC) $(MANUAL) $(ARCH_FLAGS) -fopenmp $(WARN) -I$(SUPPORT) $(SUPPORT)/test_gemm.c $(BUILD)/reference.o $(KERNEL)/MMult_openmp.c -o $@ $(LIBS)

# ---- 编译器优化报告（报告"说明"栏截图用）----
reports: $(BUILD)/unroll_report.txt $(BUILD)/unroll_missed.txt $(BUILD)/vec_report.txt
$(BUILD)/unroll_report.txt: $(KERNEL)/MMult_naive.c
	$(CC) -c -O3 -funroll-all-loops -fopt-info-loop-optimized=$@ $< -o $(BUILD)/_r1.o
$(BUILD)/unroll_missed.txt: $(KERNEL)/MMult_naive.c
	$(CC) -c -O3 -funroll-loops -fopt-info-loop-missed=$@ $< -o $(BUILD)/_r2.o
$(BUILD)/vec_report.txt: $(KERNEL)/MMult_naive.c
	$(CC) -c -O3 $(ARCH_FLAGS) -ffast-math -fopt-info-vec-all=$@ $< -o $(BUILD)/_r3.o

# ---- 单个版本运行（输出 "M,N,K,block,time_s,gflops,status"）----
run-naive: naive
	$(BUILD)/test_naive_O0 $(SIZE) $(SIZE) $(SIZE)
run-unroll8: unroll8
	$(BUILD)/test_unroll8 $(SIZE) $(SIZE) $(SIZE)
run-simd: simd
	$(BUILD)/test_simd $(SIZE) $(SIZE) $(SIZE)
run-block: block
	$(BUILD)/test_block $(SIZE) $(SIZE) $(SIZE) 32
run-pack: pack
	$(BUILD)/test_pack_simd $(SIZE) $(SIZE) $(SIZE)
run-openblas: openblas
	$(BUILD)/test_openblas $(SIZE) $(SIZE) $(SIZE)
run-kml: kml
	KML_BLAS_THREAD_TYPE=PTHREAD BLAS_NUM_THREADS=4 \
	LD_LIBRARY_PATH="$(KML_ROOT)/lib/$(KML_VARIANT):$${LD_LIBRARY_PATH-}" \
	$(BUILD)/test_kml $(SIZE) $(SIZE) $(SIZE)
run-gpu-naive: gpu-naive
	$(BUILD)/test_gpu_naive $(SIZE) $(SIZE) $(SIZE)
run-gpu-cublas: gpu-cublas
	$(BUILD)/test_gpu_cublas $(SIZE) $(SIZE) $(SIZE)
run-fp32: fp32
	$(BUILD)/fp32_demo $(SIZE) $(SIZE)
run-pthread2: pthread2
	$(BUILD)/test_pthread2 $(SIZE) $(SIZE) $(SIZE)
run-pthread4: pthread4
	$(BUILD)/test_pthread4 $(SIZE) $(SIZE) $(SIZE)
run-openmp: openmp
	$(BUILD)/test_openmp $(SIZE) $(SIZE) $(SIZE)

# ---- 批量对比 ----
run-task2: all
	bash $(TOOLS)/run_task2.sh $(SIZE)
run-task3: block
	bash $(TOOLS)/run_task3.sh
run-task4: pack
	bash $(TOOLS)/run_task4.sh

help:
	@echo "how-to-optimize-gemm 构建目标："
	@echo "  make all                    构建全部内核"
	@echo "  make run-naive|unroll8|simd|block|pack|openblas|kml|openmp"
	@echo "  make run-gpu-naive|run-gpu-cublas    GPU 双精度（需 nvcc）"
	@echo "  make run-fp32 [SIZE=n]                GPU 单精度演示"
	@echo "  make run-pthread2|run-pthread4"
	@echo "  make run-task2 [SIZE=n]     五组对比表（默认 N=512）"
	@echo "  make run-task3              分块大小扫描 -> build/task3.csv"
	@echo "  make run-task4              综合优化 -> build/task4.csv"
	@echo "  make reports                编译器优化报告文本"
	@echo "  python3 tools/plot_gflops.py 画 task3/4 曲线"
	@echo "  make clean                  清理"

clean:
	rm -rf $(BUILD)/test_* $(BUILD)/reference.o $(BUILD)/*_r?.o \
	       $(BUILD)/unroll_*.txt $(BUILD)/vec_report.txt $(BUILD)/*.csv $(BUILD)/*.png
