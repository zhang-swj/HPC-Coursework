# Makefile —— 实验九：矩阵乘法单核优化
#
# 常用命令：
#   make help          查看所有目标说明
#   make task2         构建任务2全部可执行文件（5 个版本对比）
#   make task3 task4   构建任务3 分块版 / 任务4 综合优化版
#   make reports       生成编译器自动优化报告（报告第 2 项截图用）
#   make run-task2     构建+运行任务2（默认 N=512，可用 SIZE=1024 覆盖）
#   make run-task3     构建+运行任务3（结果写入 build/task3.csv）
#   make run-task4     构建+运行任务4（结果写入 build/task4.csv）
#   make clean         清理 build 目录
#
# 鲲鹏(aarch64)上自动使用 -mcpu=native；本地 x86_64 验证用 -march=native -mfma。

UNAME := $(shell uname -m)

ifeq ($(UNAME),aarch64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS := -march=native -mfma
endif

CC     ?= gcc
WARN   := -Wall -Wextra
# 手动优化版本统一用 -O2 并关闭自动向量化，隔离编译器自动优化的影响
MANUAL := -O2 -fno-tree-vectorize
BUILD  := build
LIBS   := -lm
SIZE   ?= 512

.PHONY: all task2 task3 task4 reports run-task2 run-task3 run-task4 help clean

all: task2 task3 task4

task2: $(BUILD)/test_mmult0_O0 \
       $(BUILD)/test_mmult0_unroll_auto \
       $(BUILD)/test_unroll8 \
       $(BUILD)/test_mmult0_vecauto \
       $(BUILD)/test_vector

task3: $(BUILD)/test_block
task4: $(BUILD)/test_final

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/reference.o: src/reference.c | $(BUILD)
	$(CC) -O2 $(WARN) -c $< -o $@

DEPS := test/test_gemm.c $(BUILD)/reference.o

# ---- 任务2：循环展开与向量化（N=512，行主序） ----

# 1. naive 基线：-O0，不加任何架构选项，保证基线纯净
$(BUILD)/test_mmult0_O0: $(DEPS) src/MMult0.c | $(BUILD)
	$(CC) -O0 $(WARN) -Isrc $^ -o $@ $(LIBS)

# 2. 编译器自动展开（报告"说明"栏填: -O3 -funroll-loops [$(ARCH_FLAGS)]）
$(BUILD)/test_mmult0_unroll_auto: $(DEPS) src/MMult0.c | $(BUILD)
	$(CC) -O3 -funroll-loops $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# 3. 内循环 8 路手动展开
$(BUILD)/test_unroll8: $(DEPS) src/MMult_unroll8.c | $(BUILD)
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# 4. 编译器自动向量化（报告"说明"栏填: -O3 -ffast-math [$(ARCH_FLAGS)]）
$(BUILD)/test_mmult0_vecauto: $(DEPS) src/MMult0.c | $(BUILD)
	$(CC) -O3 -ffast-math $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# 5. 手动向量化（NEON / AVX intrinsic）
$(BUILD)/test_vector: $(DEPS) src/MMult_vector.c | $(BUILD)
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# ---- 任务3：C 分块（分块大小用第 4 个运行参数传入） ----
$(BUILD)/test_block: $(DEPS) src/MMult_block.c | $(BUILD)
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# ---- 任务4：综合优化（分块+重排+向量化） ----
$(BUILD)/test_final: $(DEPS) src/MMult_final.c | $(BUILD)
	$(CC) $(MANUAL) $(ARCH_FLAGS) $(WARN) -Isrc $^ -o $@ $(LIBS)

# ---- 编译器优化报告（报告第 2 项截图用） ----
reports: $(BUILD)/unroll_report.txt $(BUILD)/unroll_missed.txt $(BUILD)/vec_report.txt

$(BUILD)/unroll_report.txt: src/MMult0.c | $(BUILD)
	$(CC) -c -O3 -funroll-all-loops -fopt-info-loop-optimized=$@ $< -o $(BUILD)/_report1.o

$(BUILD)/unroll_missed.txt: src/MMult0.c | $(BUILD)
	$(CC) -c -O3 -funroll-loops -fopt-info-loop-missed=$@ $< -o $(BUILD)/_report2.o

$(BUILD)/vec_report.txt: src/MMult0.c | $(BUILD)
	$(CC) -c -O3 $(ARCH_FLAGS) -ffast-math -fopt-info-vec-all=$@ $< -o $(BUILD)/_report3.o

# ---- 一键运行 ----
run-task2: task2
	bash scripts/run_task2.sh $(SIZE)
run-task3: task3
	bash scripts/run_task3.sh
run-task4: task4
	bash scripts/run_task4.sh

help:
	@echo "实验九 构建目标："
	@echo "  make task2/task3/task4   构建各任务可执行文件（build/ 下）"
	@echo "  make reports             生成编译器优化报告文本（截图用）"
	@echo "  make run-task2 [SIZE=n]  运行任务2五组对比（默认 N=512）"
	@echo "  make run-task3           运行任务3分块扫描 -> build/task3.csv"
	@echo "  make run-task4           运行任务4综合优化 -> build/task4.csv"
	@echo "  bash scripts/collect_env.sh   收集报告第 1 项环境信息"
	@echo "  python3 scripts/plot_gflops.py 画任务3/4曲线 -> build/gflops_curves.png"
	@echo "  make clean               清理"

clean:
	rm -rf $(BUILD)
