/* print_rowmajor_layout.c —— 行主序存储地址打印验证（实验1，原名 row_major.c）
 *
 * 打印一个 3×2 double 数组每个元素的地址，直观验证行主序下
 * 同一行元素地址连续、跨行间隔一行的存储布局（实验5 问题3 的辅助验证）。
 * 编译：gcc -o print_rowmajor_layout print_rowmajor_layout.c
 */
#include <stdio.h>

#define M 3
#define K 2

void printf_addr(int row, int col, double matrix[row][col] ){
  for(int i=0; i<row; i++){
    for(int j=0; j<col;j++){
        printf("matrix[%d][%d] addr:0x%lx\n", i, j, (long unsigned int)&matrix[i][j]);
    }
    printf("\n");
  }
}


void main()
{
    double A[M][K] = { {1.0,  -3.0},
                      {2.0,  4.0},
                      {1.0, -1.0} };         

    printf_addr(M,K,A);

}


