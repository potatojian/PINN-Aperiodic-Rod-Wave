/* header -------------------------------------------------------------------*/
/**
  * 文件名称：matrix.h
  * 日    期：2023/12/07
  * 作    者：mrpotato
  * 简    述：矩阵运算头文件
  */ 
#ifndef _matrix_h
#define _matrix_h

/* includes -----------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* typedef ------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
extern int MATRIX_zgesv(std::complex<double> *M, std::complex<double> *V,
        int k);
extern int MATRIX_zgeinv(std::complex<double> *a, std::complex<double> *inv,
        int k);
extern int MATRIX_zgemm(std::complex<double> *Va, std::complex<double> *M,
        std::complex<double> *Vb, int m, int n, int k);
extern int MATRIX_zprint(std::complex<double> *a, int ai, int aj);

#endif
/* end of file --------------------------------------------------------------*/
