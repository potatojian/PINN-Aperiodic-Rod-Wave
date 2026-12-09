/* header -------------------------------------------------------------------*/
/**
  * 文件名称：basic.h
  * 日    期：2025/03/27
  * 作    者：mrpotato
  * 简    述：工程内所有文件都要添加的声明
  */ 
#ifndef _basic_h
#define _basic_h

//#define _POSIX_C_SOURCE 200112L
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
#include <gsl/gsl_complex.h>
#include <gsl/gsl_complex_math.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_blas.h>

#include <cuda_runtime.h>    // For engine
#include <cublas_v2.h>       // For matrix
#include <curand.h>          // For rand generation
#include <cudnn.h>           // For deep learning

#include <complex>   // For complex number calculation
#include <iostream>
#include <vector>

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
//#define BATCH 1
#define IPUT_DNSE_C 5
#define DNSE_ACTV_C 1024
#define DNSE_OPUT_C 2

#define INIT_WEIGHTS 0.1
#define INIT_WEIGHTS_MAX 0.1

// simulation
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

#define PLOT_MIN_OMEGA 0.0
#define PLOT_MID_OMEGA 1.0
#define PLOT_MAX_OMEGA 25.0
#define PLOT_MIN_omega 0.0
#define PLOT_MID_omega 8.0e2
#define PLOT_MAX_omega 5.0e3
#define PLOT_MU 1.0
#define PLOT_ZETA 0.01

// optimization
#define ITER_MAX 2048
#define THR_DX 1.0e-6 // 第一层：严格收敛容差
#define THR_DR 1.0e-6
#define STAG_CAP_DX 1.0e-2 // 第二层：停滞判据允许触发的最高残差上限（保证物理精度 < 1%）
#define STAG_CAP_DR 1.0e-2
#define STAG_WINDOW 200 // 滑动窗口总长度（前100步vs后100步）
#define RELAX_ALPHA 0.5 // 欠松弛因子 (1.0为原直接迭代，0.5用于抑制高Q共振极限环)

// files
#define OPUT_FILE "Oput.csv"
#define RES_FILE "Residual.dat"
#define PLOT_FILE "Plot.tmp"
#define MODEL_FILE "../model.bin"

// basic targetPlot
//#define RESOLUTION_P 1000
//#define LINE_P 5
//#define BATCH 1
//---------------------------------
//#define PLOT_ANA_MU
//#define PLOT_NNA_MU
//#define PLOT_ERR_MU
//#define PLOT_ANA_ZETA
//#define PLOT_NNA_ZETA
//#define PLOT_ERR_ZETA

// set BATCH = layers in this group
//#define RESOLUTION_P 100
//#define RESOLUTION_O 100
//#define BATCH 4
//---------------------------------
//#define PLOT_NN_BF2
//#define PLOT_NN_DF2
//#define PLOT_ERR_BF2
//#define PLOT_ERR_DF2

// set BATCH par calculated in this group
#define CELL_NUM 4
#define RESOLUTION_P 1000
#define LINE_P 5
#define BATCH (2 * RESOLUTION_P * LINE_P * CELL_NUM)
//---------------------------------
//#define PLOT_ANA_AP0
//#define PLOT_NNA_AP0
//#define PLOT_ANA_AP1
#define PLOT_NNA_AP1

/* variables ----------------------------------------------------------------*/
const std::complex<double> IMAG_I(0.0, 1.0); // 替代 C99 的 I

/* function prototypes ------------------------------------------------------*/

#endif
/* end of file --------------------------------------------------------------*/

