/* header -------------------------------------------------------------------*/
/**
  * 文件名称：ga.cu
  * 日    期：2022/09/03
  * 作    者：mrpotato
  * 简    述：遗传算法
  */ 

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "ga.h"

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
void gaInitialGenerating(float (*DNAlist)[NUM_DNA], gsl_rng *gsGen);
void gaSetDNAdata(float (*DNAlist)[NUM_DNA], double (*kx)[NUM_R-1],
        double (*mu)[NUM_R], double (*zeta)[NUM_R]);
void gaGetFitness(unsigned int id);
void gaArrangeFitness(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        float *incidenceList);
int gaSelectIndividual(_fitness_tag *fitnessTag, float *incidenceList,
        gsl_rng *gsGen);
void gaCrossover(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        float *incidenceList, gsl_rng *gsGen);
void gaMutate(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        gsl_rng *gsGen);
void gaPrintEvoResult(_fitness_tag *fitnessTag);
void gaFilePrintEvoResult(FILE *fp, int E, float (*DNAlist)[NUM_DNA],
        _fitness_tag *fitnessTag);

/* user code ----------------------------------------------------------------*/
/* user code begin 0*/

/* user code end 0*/

/* user code begin 3*/
/**
  * 函数功能：生成并初始化所有个体
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaInitialGenerating(float (*DNAlist)[NUM_DNA], gsl_rng *gsGen)
{
    float z_ch = (float)(A_CS * std::sqrt(E_Y * RHO_A));
    for (int Id = 0; Id < NUM_I; ++ Id)
    {
        for (int R = 0; R < NUM_R; ++ R)
        {
            if (R != (NUM_R-1))
            {DNAlist[Id][R] = (float)gsl_rng_uniform(gsGen);}
            DNAlist[Id][R+NUM_R-1]
                = (float)gsl_rng_uniform_range(gsGen, MIN_M, MAX_M);
            DNAlist[Id][R+2*NUM_R-1]
                = (float)gsl_rng_uniform_range(gsGen, MIN_K, MAX_K);
            DNAlist[Id][R+3*NUM_R-1]
                = (float)gsl_rng_uniform_range(gsGen, MIN_C, MAX_C);
        }
//        DNAlist[Id][NUM_DNA-2]
//            = (float)gsl_rng_uniform_range(gsGen, MIN_Z, MAX_Z);
        DNAlist[Id][NUM_DNA-2] = z_ch;
        DNAlist[Id][NUM_DNA-1] = 0.0f;
    }
}

/**
  * 函数功能：设置DNA中的无量纲参数
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaSetDNAdata(float (*DNAlist)[NUM_DNA], double (*kx)[NUM_R-1],
        double (*mu)[NUM_R], double (*zeta)[NUM_R])
{
    for (int Id = 0; Id < NUM_I; ++ Id)
    {
        double sx_total = 0.0;
        double z_ch = (double)DNAlist[Id][NUM_DNA - 2];

        for (int R = 0; R < (NUM_R-1); ++ R)
        {sx_total += (double)DNAlist[Id][R];}
        for (int R = 0; R < NUM_R; ++ R)
        {
            double m = (double)DNAlist[Id][R+NUM_R-1];
            double K = (double)DNAlist[Id][R+2*NUM_R-1];
            double C = (double)DNAlist[Id][R+3*NUM_R-1];

            if (R != (NUM_R-1))
            {
                double x_r = (sx_total > 1.0e-12)
                    ? -(VAL_LENGTH*((double)DNAlist[Id][R]/sx_total)+MIN_X)
                    : -(VAL_LENGTH / (double)(NUM_R - 1) + MIN_X);
                double eta = std::sqrt(K*RHO_A/(m*E_Y));
                kx[Id][R] = eta*x_r;
            }

            double sqrt_mK = std::sqrt(m*K);

            mu[Id][R] = sqrt_mK/z_ch; // mu[Id][R] = 0.2;
            zeta[Id][R] = 0.5 * C / sqrt_mK; // zeta[Id][R] = 0.01;
            if (mu[Id][R] < MIN_MU || mu[Id][R] > MAX_MU)
            {printf("Extra mu: %.9f (Id=%d, R=%d)\r\n", mu[Id][R], Id, R);}
            if (zeta[Id][R] < MIN_ZETA || zeta[Id][R] > MAX_ZETA)
            {printf("Extra zeta: %.9f (Id=%d, R=%d)\r\n", zeta[Id][R], Id, R);}
        }
        DNAlist[Id][NUM_DNA-1] = 0.0f;
//        printf("ID: %d; ", Id);
//        printf("sigs = %.9f, %.9f, %.9f; ", kx[Id][0], kx[Id][1], kx[Id][2]);
//        printf("mus = %.9f, %.9f, %.9f, %.9f; ", mu[Id][0], mu[Id][1],
//            mu[Id][2], mu[Id][3]);
//        printf("zetas = %.9f, %.9f, %.9f, %.9f\r\n", zeta[Id][0], zeta[Id][1],
//            zeta[Id][2], zeta[Id][3]);
    }
}

/**
  * 函数功能：所有个体适应度排序
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：冒泡排序并初始化概率列表
  */
void gaArrangeFitness(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        float *incidenceList)
{
    for (int Id = 0; Id < NUM_I; ++ Id)
    {
        fitnessTag[Id].fitness = DNAlist[Id][NUM_DNA-1];
        fitnessTag[Id].number = Id;
    }
    for (int i = 0; i < NUM_I; ++ i)
    {
        for (int j = 0; j < (NUM_I-1-i); ++ j)
        {
            if(fitnessTag[j].fitness < fitnessTag[j+1].fitness)
            {
                _fitness_tag tempTag = fitnessTag[j];
                fitnessTag[j] = fitnessTag[j+1];
                fitnessTag[j+1] = tempTag;
            }
        }
    }
    incidenceList[0] = fitnessTag[0].fitness;
    for (int Id = 1; Id < NUM_S; ++ Id)
    {incidenceList[Id] = incidenceList[Id-1] + fitnessTag[Id].fitness;}
}

/**
  * 函数功能：轮盘赌方式选择一个个体
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
int gaSelectIndividual(_fitness_tag *fitnessTag, float *incidenceList,
        gsl_rng *gsGen)
{
    float total_fit = incidenceList[NUM_S-1];
    if (total_fit <= 0.0f)
    {
        unsigned long idx = gsl_rng_uniform_int(gsGen, NUM_S);
        return fitnessTag[idx].number;
    }
    float random = (float)gsl_rng_uniform_range(gsGen, 0.0,
            (double)incidenceList[NUM_S-1]);
    for (int Id = 0; Id < NUM_S; ++ Id)
    {
        if (random < incidenceList[Id]) {return fitnessTag[Id].number; break;}
    }
    return fitnessTag[NUM_S - 1].number;
}

/**
  * 函数功能：进行一轮杂交
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaCrossover(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        float *incidenceList, gsl_rng *gsGen)
{
    for (int Id = NUM_S; Id < NUM_I; ++ Id)
    {
        int dad = gaSelectIndividual(fitnessTag, incidenceList, gsGen);
        int mom = gaSelectIndividual(fitnessTag, incidenceList, gsGen);
        int offspring = fitnessTag[Id].number;
        for (int i = 0; i < (NUM_DNA-1); ++ i)
        {
            if (((float)gsl_rng_uniform(gsGen)) <= 0.5f)
            {DNAlist[offspring][i] = DNAlist[dad][i];}
            else {DNAlist[offspring][i] = DNAlist[mom][i];}
        }
        DNAlist[offspring][NUM_DNA - 1] = 0.0f;
    }
}

/**
  * 函数功能：进行一轮变异
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaMutate(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        gsl_rng *gsGen)
{
    for (int Id = 1; Id < NUM_I; ++ Id)
    {
        int number = fitnessTag[Id].number;

        float variance = VAR_MUTATION;
        for (int R = 0; R < (NUM_R-1); ++ R)
        {
            if (((float)gsl_rng_uniform(gsGen)) < RAT_MUTATION)
            {
                float character
                    = gsl_rng_normal(gsGen, DNAlist[number][R], variance);
                while (character < 0.0f) {character += 1.0f;}
                while (character > 1.0f) {character -= 1.0f;}
                DNAlist[number][R] = character;
            }
        }

        float range = MAX_M-MIN_M; variance = VAR_MUTATION*range;
        for (int R = 0; R < NUM_R; ++ R)
        {
            if (((float)gsl_rng_uniform(gsGen))< RAT_MUTATION)
            {
                float character = gsl_rng_normal(
                    gsGen, DNAlist[number][R+NUM_R-1], variance);
                while (character < MIN_M) {character += range;}
                while (character > MAX_M) {character -= range;}
                DNAlist[number][R+NUM_R-1] = character;
            }
        }

        range = MAX_K-MIN_K; variance = VAR_MUTATION*range;
        for (int R = 0; R < NUM_R; ++ R)
        {
            if (((float)gsl_rng_uniform(gsGen))< RAT_MUTATION)
            {
                float character = gsl_rng_normal(
                    gsGen, DNAlist[number][R+2*NUM_R-1], variance);
                while (character < MIN_K) {character += range;}
                while (character > MAX_K) {character -= range;}
                DNAlist[number][R+2*NUM_R-1] = character;
            }
        }

        range = MAX_C-MIN_C; variance = VAR_MUTATION*range;
        for (int R = 0; R < NUM_R; ++ R)
        {
            if (((float)gsl_rng_uniform(gsGen))< RAT_MUTATION)
            {
                float character = gsl_rng_normal(
                    gsGen, DNAlist[number][R+3*NUM_R-1], variance);
                while (character < MIN_C) {character += range;}
                while (character > MAX_C) {character -= range;}
                DNAlist[number][R+3*NUM_R-1] = character;
            }
        }
/*
        if (((float)gsl_rng_uniform(gsGen))< RAT_MUTATION)
        {
            range = MAX_Z-MIN_Z; variance = VAR_MUTATION*range;
            float character = gsl_rng_normal(
                gsGen, DNAlist[number][NUM_DNA-2], variance);
            while (character < MIN_Z) {character = += range;}
            while (character > MAX_Z) {character = -= range;}
            DNAlist[Id][NUM_DNA-2] = character;
        }
*/
    }
}

/**
  * 函数功能：打印结果
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaPrintEvoResult(_fitness_tag *fitnessTag)
{
    for (int Id = 0; Id < NUM_I; ++ Id)
    {
        printf("sequence:%d; ID number:%d; fitness: %.9f.\r\n", Id,
                fitnessTag[Id].number, fitnessTag[Id].fitness);
    }
}

/**
  * 函数功能：打印文档
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
void gaFilePrintEvoResult(FILE *fp, int E, float (*DNAlist)[NUM_DNA],
        _fitness_tag *fitnessTag)
{
    for (int Id = 0; Id < NUM_I; ++ Id)
    {
        int number = fitnessTag[Id].number;
        fprintf(fp, "%d,%d,%d,", E, Id, number);
        for (int i = 0; i < (NUM_DNA-1); ++ i)
        {fprintf(fp, "%.9f,", DNAlist[number][i]);}
        fprintf(fp, "%.9f\n", DNAlist[number][NUM_DNA-1]);
    }
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/

