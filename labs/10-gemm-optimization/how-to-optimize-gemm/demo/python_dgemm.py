# code:utf-8
"""python_dgemm.py —— Python naive 与 NumPy 对比（实验2，原名 my_python_dgemm.py）

规模 n ∈ {4, 16, 64, 256}，每个规模重复 3 次取最短：
纯 Python 三重循环 vs numpy.dot，打印 GFLOPS 表格与加速比，
并先校验两法结果一致（容差 1e-10）。实验2 报告中"Python naive"
与"Python numpy"两行数据的来源。
"""
import random
import time
import numpy as np

TOLERANCE = 1e-10
n_list = [4, 16, 64, 256] 
nrepeats = 3  # 重复3次取最小值

def naive_gemm(A, B):
    """使用纯Python实现矩阵乘法"""
    n = len(A)
    gflops = 2 * n * n * n / (1000 * 1000 * 1000)
    elapsed_time = float('inf')
    
    for repeat in range(nrepeats):
        C = [[0 for row in range(n)] for col in range(n)]
        start = time.time()
        
        # 矩阵乘法
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    C[i][j] += A[i][k] * B[k][j]
        
        end = time.time()
        tmp_time = end - start
        if tmp_time < elapsed_time:
            elapsed_time = tmp_time
    
    return gflops / elapsed_time

def numpy_gemm(A, B):
    """使用NumPy实现矩阵乘法"""
    n = len(A)
    # 将Python列表转换为NumPy数组
    A_np = np.array(A, dtype=np.float64)
    B_np = np.array(B, dtype=np.float64)
    
    gflops = 2 * n * n * n / (1000 * 1000 * 1000)
    elapsed_time = float('inf')
    
    for repeat in range(nrepeats):
        start = time.time()
        C = np.dot(A_np, B_np)
        end = time.time()
        tmp_time = end - start
        if tmp_time < elapsed_time:
            elapsed_time = tmp_time
    
    return gflops / elapsed_time

def verify_result(A, B):
    """验证naive和numpy的结果是否一致"""
    n = len(A)
    
    # 使用naive方法计算
    C_naive = [[0 for row in range(n)] for col in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C_naive[i][j] += A[i][k] * B[k][j]
    
    # 使用numpy方法计算
    A_np = np.array(A, dtype=np.float64)
    B_np = np.array(B, dtype=np.float64)
    C_numpy = np.dot(A_np, B_np)
    
    # 比较结果
    max_diff = 0
    for i in range(n):
        for j in range(n):
            diff = abs(C_naive[i][j] - C_numpy[i][j])
            if diff > max_diff:
                max_diff = diff
    
    return max_diff < TOLERANCE, max_diff

# 主程序
print("=" * 70)
print("矩阵乘法性能对比 (Naive Python vs NumPy)")
print("=" * 70)
print(f"{'矩阵规模(n)':>12} {'Naive GFLOPS':>15} {'NumPy GFLOPS':>15} {'加速比':>10}")
print("-" * 70)

for n in n_list:
    # 生成相同的随机矩阵
    A = [[random.random() for row in range(n)] for col in range(n)]
    B = [[random.random() for row in range(n)] for col in range(n)]
    
    # 验证结果正确性
    is_correct, max_diff = verify_result(A, B)
    
    # 计算性能
    naive_gflops = naive_gemm(A, B)
    numpy_gflops = numpy_gemm(A, B)
    speedup = numpy_gflops / naive_gflops if naive_gflops > 0 else 0
    
    # 输出结果
    print(f"{n:12d} {naive_gflops:15.4f} {numpy_gflops:15.4f} {speedup:10.2f}x  ")
    
    # 如果不正确，显示最大差异
    if not is_correct:
        print(f"  警告: 结果验证失败，最大差异 = {max_diff:.2e}")

print("=" * 70)
print(f"验证容差: {TOLERANCE:.0e}")
print(f"每个规模重复次数: {nrepeats} (取最短时间)")
print("=" * 70)