/* header -------------------------------------------------------------------*/
/**
  * 文件名称：main.cu
  * 日    期：2025/08/26
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "analytical.h"
#include "dense.h"
#include "ga.h"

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

uint64_t iter_b = 0;
float beta1Pow = 1.0f, beta2Pow = 1.0f;

/* population */
float DNAlist[NUM_I][NUM_DNA];// [sx]*3 [m][k][c]*4 [z] [适应度]
/* arrange */
_fitness_tag fitnessTag[NUM_I];
float incidenceList[NUM_S];

/* function prototypes ------------------------------------------------------*/
double gsl_rng_uniform_range(const gsl_rng *gsGen, double a, double b);
double gsl_rng_normal(const gsl_rng *gsGen, double mu, double sigma);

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
    const int gpu_list[] = GPU_LIST;
    CHECK_CUDA(cudaSetDevice(gpu_list[0]));

    printf("\r\n");
    printf("__________________________________________________________________"
            "______________\r\n");
    printf("**Potatos_PINN_Test Begin-->\r\n");
    printf("__________________________________________________________________"
            "______________\r\n");

    // GPU rand
    curandGenerator_t cuGen;
    curandCreateGenerator(&cuGen, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(cuGen, (unsigned long long)time(NULL));

    // CPU GSL rand should in pthread function
    gsl_rng *gsGen = gsl_rng_alloc(gsl_rng_mt19937);
    gsl_rng_set(gsGen, (unsigned long)time(NULL));

    nnExecuteModel(ITER_EVO_MAX, cuGen, gsGen);

    curandDestroyGenerator(cuGen);
    gsl_rng_free(gsGen);
    /* user code end 2*/

    return 0;
}

/* user code begin 3*/
/**
  * 函数功能：GSL CPU 按照均匀分布生成一个随机数
  * 输入参数：double a, double b（分布域的左端点和右端点）
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
double gsl_rng_uniform_range(const gsl_rng *gsGen, double a, double b)
{
    double u = gsl_rng_uniform(gsGen);
    return a + (b - a) * u;
}

/**
  * 函数功能：GSL CPU 按照自然分布生成一个随机数
  * 输入参数：double mu, double sigma（分布的期望和方差）
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
double gsl_rng_normal(const gsl_rng *gsGen, double mu, double sigma)
{
    double z = gsl_ran_gaussian(gsGen, sigma);
    return mu + z;
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/

