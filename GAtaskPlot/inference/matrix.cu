/* header -------------------------------------------------------------------*/
/**
  * 文件名称：matrix.c
  * 日    期：2023/12/07
  * 作    者：mrpotato
  * 简    述：矩阵运算函数
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "matrix.h"

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
int MATRIX_zgesv(std::complex<double> *M, std::complex<double> *V, int k);
int MATRIX_zgeinv(std::complex<double> *a, std::complex<double> *inv, int k);
int MATRIX_zgemm(std::complex<double> *Va, std::complex<double> *M,
        std::complex<double> *Vb, int m, int n, int k);
int MATRIX_zprint(std::complex<double> *a, int ai, int aj);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
/**
  * 函数功能：线性求解
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：复数线性方程组求解 M * X = V (结果覆盖存入 V)
  */
int MATRIX_zgesv(std::complex<double> *M, std::complex<double> *V, int k)
{
    if (!V || !M) return -98;

    // 1. 使用 view 直接映射外部行主序内存，零拷贝封装
    gsl_matrix_complex_view m_view = gsl_matrix_complex_view_array((double *)M, k, k);
    gsl_vector_complex_view v_view = gsl_vector_complex_view_array((double *)V, k);

    gsl_permutation *p = gsl_permutation_alloc(k);
    if (!p) return -99;

        int signum = 0;

    // 2. LU 分解 (注意：与 LAPACKE_zgesv 一样，该操作会原地修改 M 的内容)
    int status = gsl_linalg_complex_LU_decomp(&m_view.matrix, p, &signum);
    if (status != GSL_SUCCESS) {gsl_permutation_free(p); return status;}

    // 3. 原地求解 (解直接覆盖写回 V)
    status = gsl_linalg_complex_LU_svx(&m_view.matrix, p, &v_view.vector);

    gsl_permutation_free(p);
    return (status == GSL_SUCCESS) ? 0 : status;
}

/**
  * 函数功能：矩阵求逆
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：inv = a^(-1)
  */
int MATRIX_zgeinv(std::complex<double> *a, std::complex<double> *inv, int k)
{
    if (!a || !inv) return -98;

    // 1. 分配工作空间并拷贝 a (不破坏原矩阵 a)
    gsl_matrix_complex *work = gsl_matrix_complex_alloc(k, k);
    if (!work) return -100;
    memcpy(work->data, a, k * k * sizeof(std::complex<double>));

    gsl_permutation *p = gsl_permutation_alloc(k);
    if (!p) {gsl_matrix_complex_free(work);return -99;}

    int signum = 0;

    // 2. LU 分解
    int status = gsl_linalg_complex_LU_decomp(work, p, &signum);
    if (status != GSL_SUCCESS) {
        gsl_permutation_free(p);
        gsl_matrix_complex_free(work);
        return status;
    }

    // 3. 使用 view 直接映射输出数组 inv，求逆结果直接写入 inv
    gsl_matrix_complex_view inv_view = gsl_matrix_complex_view_array((double *)inv, k, k);
    status = gsl_linalg_complex_LU_invert(work, p, &inv_view.matrix);

    gsl_permutation_free(p);
    gsl_matrix_complex_free(work);
    return (status == GSL_SUCCESS) ? 0 : status;
}

/**
  * 函数功能：矩阵内积
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：Vb = M * Va
  */
int MATRIX_zgemm(std::complex<double> *Va, std::complex<double> *M,
    std::complex<double> *Vb, int m, int n, int k)
{
    if (!Va || !M) return -98;

    gsl_matrix_complex_view m_view  = gsl_matrix_complex_view_array((double *)M,  m, k);
    gsl_matrix_complex_view va_view = gsl_matrix_complex_view_array((double *)Va, k, n);
    gsl_matrix_complex_view vb_view = gsl_matrix_complex_view_array((double *)Vb, m, n);

    gsl_complex alpha = gsl_complex_rect(1.0, 0.0);
    gsl_complex beta  = gsl_complex_rect(0.0, 0.0);

    // 调用 GSL BLAS 复数矩阵乘法：Vb = alpha * M * Va + beta * Vb
    int status = gsl_blas_zgemm(CblasNoTrans, CblasNoTrans, alpha,
        &m_view.matrix, &va_view.matrix, beta, &vb_view.matrix);

    return (status == GSL_SUCCESS) ? 0 : status;
}

/**
  * 函数功能：打印矩阵
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：
  */
int MATRIX_zprint(std::complex<double> *a, int ai, int aj)
{
    if (!a) return -98;
    for (int i = 0; i < ai; ++i)
    {
        for (int j = 0; j < aj; ++j)
        {
            std::complex<double> val = a[i * aj + j];
            printf(" %6.2lf%+6.2lfi", val.real(), val.imag());
        }
        printf("\n");
    }
    return 0;
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/

