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
int analyticalLoss(double b2_B, double b2_D, double omega, double mu,
        double zeta, double ym_Bh, double ym_Dh, double *ym_Bdf,
        double *ym_Ddf, double *loss);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
/**
  * 函数功能：analytical loss updating
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：
  */
int analyticalLoss(double b2_B, double b2_D, double omega, double mu,
        double zeta, double ym_Bh, double ym_Dh, double *ym_Bdf,
        double *ym_Ddf, double *loss)
{
    double La = 1.0-omega*omega*(1.0+zeta*mu);
    double Lb = omega*(2.0*zeta+0.5*mu);
    double invR = 1.0/sqrt(La*La+Lb*Lb);

    double e1 = invR*(La*ym_Bh+Lb*ym_Dh)-1.0-b2_B;
    double e2 = invR*(-Lb*ym_Bh+La*ym_Dh)-b2_D;
//    printf("e1 = %.4f, e2 = %.4f\n",e1, e2);

    *loss = e1*e1 + e2*e2;

    *ym_Bdf = 2.0*invR*(e1*La-e2*Lb);
    *ym_Ddf = 2.0*invR*(e1*Lb+e2*La);

//    printf("b1B= %.4f, b1D= %.4f, f2B= %.4f, f2D= %.4f, mD= %.4f, mB= %.4f\n",
//        *b1_Bdf, *b1_Ddf, *f2_Bdf, *f2_Ddf, *m_Bdf, *m_Ddf);
    return 1;
}


/* user code end 3*/

/* end of file --------------------------------------------------------------*/
