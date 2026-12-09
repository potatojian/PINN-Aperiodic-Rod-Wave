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
extern int analyticalLoss(double b2_B, double b2_D, double omega, double mu,
        double zeta, double gamma, double ym_Bh, double ym_Dh,
        double *ym_Bdf, double *ym_Ddf, double *loss);

#endif
/* end of file --------------------------------------------------------------*/
