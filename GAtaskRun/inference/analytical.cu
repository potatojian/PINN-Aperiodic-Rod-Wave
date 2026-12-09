/* header -------------------------------------------------------------------*/
/**
  * 文件名称：analytical.cu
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
int analyticalSol(double b2_R, double b2_I, double omega, double mu,
        double zeta, double *b1_R, double *b1_I, double *f2_R, double *f2_I);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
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
    using namespace std;
    const complex<double> I(0.0, 1.0);

    complex<double> r, t, den;
    den = 1.0 - omega / (2.0 * I * mu) * (1.0 + 2.0 * I * omega * zeta) /
          (1.0 - omega * omega + 2.0 * I * omega * zeta);
    t = 1.0 / den; r = t - 1.0;
    // printf("t = %.4f + %.4fi\n", real(t), imag(t));
    // printf("r = %.4f + %.4fi\n", real(r), imag(r));

    // double checkRT = norm(r) + norm(t); // 相当于 |r|^2 + |t|^2
    // printf("check = %.4f\n", checkRT);

    complex<double> f1, f2, b1, b2;
    f1 = 1.0; // 相当于 1 + 0i
    b2 = complex<double>(b2_R, b2_I);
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
