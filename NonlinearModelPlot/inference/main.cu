/* header -------------------------------------------------------------------*/
/**
  * 文件名称：main.c
  * 日    期：2025/03/27
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "analytical.h"
//#include "matrix.h"
#include "dense.h"

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/
#define INIT_GLOBAL(name) \
    float h_w##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    float h_b##name[DNSE_ACTV_C]; \
    float h_Mw##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    float h_Mb##name[DNSE_ACTV_C]; \
    float h_Vw##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    float h_Vb##name[DNSE_ACTV_C];

float h_x[BATCH * IPUT_DNSE_C];
float h_w1[DNSE_ACTV_C * IPUT_DNSE_C];
float h_b1[DNSE_ACTV_C];
float h_Mw1[DNSE_ACTV_C * IPUT_DNSE_C];
float h_Mb1[DNSE_ACTV_C];
float h_Vw1[DNSE_ACTV_C * IPUT_DNSE_C];
float h_Vb1[DNSE_ACTV_C];
INIT_GLOBAL(2);INIT_GLOBAL(3);INIT_GLOBAL(4);
INIT_GLOBAL(5);INIT_GLOBAL(6);INIT_GLOBAL(7);
float h_w8[DNSE_OPUT_C * DNSE_ACTV_C];
float h_b8[DNSE_OPUT_C];
float h_Mw8[DNSE_OPUT_C * DNSE_ACTV_C];
float h_Mb8[DNSE_OPUT_C];
float h_Vw8[DNSE_OPUT_C * DNSE_ACTV_C];
float h_Vb8[DNSE_OPUT_C];
float h_y[BATCH * DNSE_OPUT_C];
float h_dy[BATCH * DNSE_OPUT_C];

uint64_t iter_b = 0;
float beta1Pow = 1.0f, beta2Pow = 1.0f;

/* function prototypes ------------------------------------------------------*/

/* user code ----------------------------------------------------------------*/
/* user code begin 0*/

/* user code end 0*/

/**
  * 函数功能：主函数
  * 输入参数：无
  * 返 回 值：int
  * 相关变量：
  * 说    明：
  */
int main()
{
    /* user code begin 2*/
    int dev = 5;
    cudaSetDevice(dev);

    printf("\r\n");
    printf("__________________________________________________________________"
            "______________\r\n");
    printf("**Potatos_PINN_Plot Begin-->\r\n");
    printf("__________________________________________________________________"
            "______________\r\n");

    // GPU rand
    curandGenerator_t cuGen;
    curandCreateGenerator(&cuGen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(cuGen, (unsigned long long)time(NULL));

    // CPU GSL rand should in pthread function
    gsl_rng *gsGen = gsl_rng_alloc(gsl_rng_mt19937);
    gsl_rng_set(gsGen, (unsigned long)time(NULL));

    ExecuteModel(ITER_MAX, cuGen, gsGen);

    curandDestroyGenerator(cuGen);
    gsl_rng_free(gsGen);

    /* user code end 2*/

    return 0;
}
/* user code begin 3*/

/* user code end 3*/

/* end of file --------------------------------------------------------------*/

