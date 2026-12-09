/* header -------------------------------------------------------------------*/
/**
  * 文件名称：basic.h
  * 日    期：2025/08/26
  * 作    者：mrpotato
  * 简    述：工程内所有文件都要添加的声明
  */ 
#ifndef _basic_h
#define _basic_h

//#ifndef M_PI
//    #define M_PI 3.141592653589793238462643383279502884
//#endif
/* includes -----------------------------------------------------------------*/
#include <stdio.h>   // For standard input/output functions
#include <string.h>  // For string manipulation functions
#include <stdlib.h>  // For memory allocation and utility functions
#include <math.h>    // For mathematical functions
//#include <stdbool.h>
#include <time.h>
#include <sys/file.h>

#include <gsl/gsl_rng.h>     //For GSL CPU rand generation
#include <gsl/gsl_randist.h>

#include <cuda_runtime.h>    // For engine
#include <cublas_v2.h>       // For matrix
#include <curand.h>          // For rand generation
#include <cudnn.h>           // For deep learning

#include <complex>   // For complex number calculation
#include <iostream>

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/
// reference neural network model structure
/*
|-----------------------------------------------------------------------------|
|-->IN_DNSE1: float32 1*9[b*c]
|
|dense1: 1*9[b*c]->1*32[b*c]
|-->DNSE1_RELU1: float32 1*32[b*c]
|
|relu1: negative_slop:0.0
|-->RELU1_DNSE2: float32 1*32[b*c]
|
|dense2: 1*32[b*c]->1*32[b*c]
|-->DNSE2_RELU2: float32 1*32[b*c]
|
|relu2: negative_slop:0.0
|-->RELU2_DNSE3: float32 1*32[b*c]
|
|dense3: 1*32[b*c]->1*4[b*c]
|-->DNSE3_SGMD: float32 1*4[b*c]
|
|sigmoid:
|-->SGMD_OPUT: float32 1*4[b*c]
|-----------------------------------------------------------------------------|
*/
// mdl
#define BATCH 256
#define IPUT_DNSE_C 6
#define DNSE_ACTV_C 1024
#define DNSE_OPUT_C 2
//#define LOAD_MODEL
//#define PLOT_MODEL

// optimization
#define ITER_MAX 1000000000
#define ITER_WARMUP 1000000
#define INIT_WEIGHTS_MAX 0.1
#define ADAM_LRATE 0.000001
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.999f
#define ADAM_EPSILON 1e-32f

// analytical
#define MIN_NORM -1.0
#define MAX_NORM 1.0
#define MAX_AMPLITUDE 1.0
#define MAX_PHASE M_PI
#define MIN_OMEGA -5.0
#define MAX_OMEGA 30.0
#define MIN_MU 0.1
#define MAX_MU 10.0
#define MIN_ZETA 0.0
#define MAX_ZETA 0.1
#define MIN_GAMMA -0.2
#define MAX_GAMMA 0.2

// CMD oput setting
#define ITER_INTERVAL 1000
#define ITER_SAVE 100000
#define ITER_PLOT 100000

#define OPUT_FILE "Oput.csv"
#define PLOT_FILE "Plot.tmp"
#define MODEL_FILE "../model.bin"

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/

#endif
/* end of file --------------------------------------------------------------*/



