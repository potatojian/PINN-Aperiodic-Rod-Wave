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
extern int analyticalRcovr(double omega, double mu, double zeta, double gamma,
        double f1_B, double f1_D, double b2_B, double b2_D, double ym_B,
        double ym_D, double *b1_B, double *b1_D, double *f2_B, double *f2_D);

#endif
/* end of file --------------------------------------------------------------*/
