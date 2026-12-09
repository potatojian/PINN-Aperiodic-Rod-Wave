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
int analyticalRcovr(double omega, double mu, double zeta, double gamma,
        double f1_B, double f1_D, double b2_B, double b2_D, double ym_B,
        double ym_D, double *b1_B, double *b1_D, double *f2_B, double *f2_D);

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
int analyticalRcovr(double omega, double mu, double zeta, double gamma,
        double f1_B, double f1_D, double b2_B, double b2_D, double ym_B,
        double ym_D, double *b1_B, double *b1_D, double *f2_B, double *f2_D)
{
    double y_B = f1_B*ym_B - f1_D*ym_D;
    double y_D = f1_D*ym_B + f1_B*ym_D;

    double w2 = omega*omega;
    double La = 1.0-w2*(1.0+zeta*mu);
    double Lb = omega*(2.0*zeta+0.5*mu);
    double invR = 1.0/sqrt(La*La+Lb*Lb);
    double s1 = w2*invR;
    double s2 = omega*invR;
    double s3 = s1*s1*s2;
    double ay = s3*y_B*y_B+s3*y_D*y_D;

    double scat_B = zeta*mu*y_B*s1 - 0.5*mu*y_D*s2 - 0.375*mu*gamma*ay*y_D;
    double scat_D = 0.5*mu*y_B*s2 + zeta*mu*y_D*s1 + 0.375*mu*gamma*ay*y_B;

    *f2_B = f1_B + scat_B;
    *f2_D = f1_D + scat_D;
    *b1_B = b2_B + scat_B;
    *b1_D = b2_D + scat_D;
    return 1;
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/
