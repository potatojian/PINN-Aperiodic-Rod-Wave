/* header -------------------------------------------------------------------*/
/**
  * 文件名称：analytical.h
  * 日    期：2025/05/15
  * 作    者：mrpotato
  * 简    述：
  */ 
#ifndef _analytical_h
#define _analytical_h

/* includes -----------------------------------------------------------------*/

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
/**
  * 函数功能：单振子散射波场解析恢复函数（CPU / GPU 通用内联）
  * 输入参数：double omega, mu, zeta - 无量纲频率、阻抗比与阻尼比；
  *           double f1_B, f1_D      - 主导侧入射波实部与负虚部；
  *           double b2_B, b2_D      - 次要侧入射波实部与负虚部；
  *           double ym_B, ym_D      - 神经网络预测的归一化振子响应；
  *           double *b1_B, *b1_D    - 输出左出射波实部与负虚部指针；
  *           double *f2_B, *f2_D    - 输出右出射波实部与负虚部指针；
  * 返 回 值：int - 执行状态（恒返回 1）
  * 相关变量：无
  * 说    明：(f1)-> | ->(f2)
  *           (b1)<- | <-(b2)
  *           由网络预测的局部振子响应结合双侧入射波解析还原出射波
  */
__host__ __device__ inline int analyticalRcovr(
        double omega, double mu, double zeta,
        double f1_B, double f1_D, double b2_B, double b2_D,
        double ym_B, double ym_D,
        double *b1_B, double *b1_D, double *f2_B, double *f2_D)
{
    double y_B = f1_B * ym_B - f1_D * ym_D;
    double y_D = f1_D * ym_B + f1_B * ym_D;
    double La  = 1.0 - omega * omega * (1.0 + zeta * mu);
    double Lb  = omega * (2.0 * zeta + 0.5 * mu);
#ifdef __CUDA_ARCH__
    double invR = rsqrt(La*La + Lb*Lb); // GPU 端自动走硬件快速倒数平方根
#else
    double invR = 1.0 / std::sqrt(La*La + Lb*Lb); // CPU 端走标准库双精度开方
#endif
    double s1 = omega * omega * invR;
    double s2 = omega * invR;

    double scat_B = zeta * mu * y_B * s1 - 0.5 * mu * y_D * s2;
    double scat_D = 0.5 * mu * y_B * s2 + zeta * mu * y_D * s1;

    *f2_B = f1_B + scat_B;
    *f2_D = f1_D + scat_D;
    *b1_B = b2_B + scat_B;
    *b1_D = b2_D + scat_D;
    return 1;
}

extern int analyticalSol(double b2_R, double b2_I, double omega, double mu,
        double zeta, double *b1_R, double *b1_I, double *f2_R, double *f2_I);

#endif
/* end of file --------------------------------------------------------------*/
