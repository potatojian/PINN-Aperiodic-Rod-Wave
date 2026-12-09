/* header -------------------------------------------------------------------*/
/**
  * 文件名称：ga.h
  * 日    期：2022/09/02
  * 作    者：mrpotato
  * 简    述：遗传算法相关声明
  */ 
#ifndef _GA_h
#define _GA_h

/* typedef ------------------------------------------------------------------*/
typedef struct
{
    float fitness;
    unsigned int number;
} _fitness_tag;

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
extern void gaInitialGenerating(float (*DNAlist)[NUM_DNA], gsl_rng *gsGen);
extern void gaSetDNAdata(float (*DNAlist)[NUM_DNA], double (*kx)[NUM_R-1],
        double (*mu)[NUM_R], double (*zeta)[NUM_R]);
extern void gaGetFitness(unsigned int id);
extern void gaArrangeFitness(float (*DNAlist)[NUM_DNA],
        _fitness_tag *fitnessTag, float *incidenceList);
extern int gaSelectIndividual(_fitness_tag *fitnessTag, float *incidenceList,
        gsl_rng *gsGen);
extern void gaCrossover(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        float *incidenceList, gsl_rng *gsGen);
extern void gaMutate(float (*DNAlist)[NUM_DNA], _fitness_tag *fitnessTag,
        gsl_rng *gsGen);
extern void gaPrintEvoResult(_fitness_tag *fitnessTag);
extern void gaFilePrintEvoResult(FILE *fp, int E, float (*DNAlist)[NUM_DNA],
        _fitness_tag *fitnessTag);

#endif
/* end of file --------------------------------------------------------------*/

