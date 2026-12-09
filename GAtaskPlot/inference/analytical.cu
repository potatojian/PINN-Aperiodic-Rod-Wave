/* header -------------------------------------------------------------------*/
/**
  * 文件名称：analytical.c
  * 日    期：2025/05/15
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "analytical.h"

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
int analyticalRcovr(double omega, double mu, double zeta, double f1_B,
        double f1_D, double b2_B, double b2_D, double ym_B, double ym_D,
        double *b1_B, double *b1_D, double *f2_B, double *f2_D);
int analyticalSol(double b2_R, double b2_I, double omega, double mu,
        double zeta, double *b1_R, double *b1_I, double *f2_R, double *f2_I);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
/**
  * 函数功能：analytical recover
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：(f1)-> | ->(f2)
              (b1)<- | <-(b2)
  */
int analyticalRcovr(double omega, double mu, double zeta, double f1_B,
        double f1_D, double b2_B, double b2_D, double ym_B, double ym_D,
        double *b1_B, double *b1_D, double *f2_B, double *f2_D)
{
    double y_B = f1_B*ym_B - f1_D*ym_D;
    double y_D = f1_D*ym_B + f1_B*ym_D;
    double La = 1.0-omega*omega*(1.0+zeta*mu);
    double Lb = omega*(2.0*zeta+0.5*mu);
    double invR = 1.0/std::sqrt(La*La+Lb*Lb);
    double s1 = omega*omega*invR;
    double s2 = omega*invR;

    double scat_B = zeta*mu*y_B*s1 - 0.5*mu*y_D*s2;
    double scat_D = 0.5*mu*y_B*s2 + zeta*mu*y_D*s1;

    *f2_B = f1_B + scat_B;
    *f2_D = f1_D + scat_D;
    *b1_B = b2_B + scat_B;
    *b1_D = b2_D + scat_D;
    return 1;
}

/**
  * 函数功能：analytical solution
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：(f1)-> | ->(f2)
              (b1)<- | <-(b2)
  */
int analyticalSol(double b2_R, double b2_I, double omega, double mu,
        double zeta, double *b1_R, double *b1_I, double *f2_R, double *f2_I)
{
    std::complex<double> r, t, den;
    den = 1.0 + 0.5*IMAG_I*omega*mu*(1.0 + 2.0*IMAG_I*omega*zeta) /
          (1.0 - omega*omega + 2.0*IMAG_I*omega*zeta);
    t = 1.0 / den; r = t - 1.0;
    // printf("t = %.4f + %.4fi\n", real(t), imag(t));
    // printf("r = %.4f + %.4fi\n", real(r), imag(r));

    // double checkRT = norm(r) + norm(t); // 相当于 |r|^2 + |t|^2
    // printf("check = %.4f\n", checkRT);

    std::complex<double> f1, f2, b1, b2;
    f1 = 1.0; // 相当于 1 + 0i
    b2 = std::complex<double>(b2_R, b2_I);
    b1 = t * b2 + r * f1;
    f2 = r * b2 + t * f1;
    // printf("b1 = %.4f + %.4fi\n", real(b1), imag(b1));
    // printf("f2 = %.4f + %.4fi\n", real(f2), imag(f2));

    *b1_R = real(b1); *b1_I = imag(b1);
    *f2_R = real(f2); *f2_I = imag(f2);
    return 1;
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/
