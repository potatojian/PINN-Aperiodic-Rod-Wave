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
#include <stdint.h>  // For uint32_t / uint64_t
#include <string.h>  // For string manipulation functions
#include <stdlib.h>  // For memory allocation and utility functions
#include <math.h>    // For mathematical functions
//#include <stdbool.h>
#include <time.h>
#include <sys/file.h>
#include <omp.h>     // For OpenMP multi-GPU parallelism

#include <gsl/gsl_rng.h>     //For GSL CPU rand generation
#include <gsl/gsl_randist.h>

#include <cuda_runtime.h>    // For engine
#include <cublas_v2.h>       // For matrix
#include <curand.h>          // For rand generation
#include <cudnn.h>           // For deep learning
#include <cuComplex.h>       // For GPU double-precision complex operations

#include <complex>   // For complex number calculation
#include <iostream>
#include <vector>
#include <algorithm>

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
// multi-GPU：填入参与计算的物理显卡编号（支持 1~6 张任意组合，如 {0, 2, 5}）
#define GPU_LIST {0, 1, 2, 4}
#define MAX_IND_PER_GPU 32 // 单卡单趟最大并行个体数

// optimization
#define ITER_TRANS_MAX 2048
#define THR_DX 1.0e-6 // 第一层：严格收敛容差
#define THR_DR 1.0e-6
#define STAG_CAP_DX 1.0e-2 // 第二层：停滞判据允许触发的最高残差上限（保证物理精度 < 1%）
#define STAG_CAP_DR 1.0e-2
#define STAG_WINDOW 200 // 滑动窗口总长度（前100步vs后100步）
#define RELAX_ALPHA 0.5 // 欠松弛因子 (1.0为原直接迭代，0.5用于抑制高Q共振极限环)

#define ITER_EVO_MAX 128
#define NUM_I 128
// warning 每代存活的数量应该小于总数量。
#define NUM_S 64
// [sx]*(NUM_R-1) [m][k][c]*NUM_R [z] [适应度]
#define NUM_DNA 17
#define RAT_MUTATION 0.1
#define VAR_MUTATION 0.01
#define THR_TRANSRAT 0.5 // 带隙目标透射系数上限

// mdl
#define NUM_R 4
#define NUM_P 1000
#define BATCH (2 * NUM_P * NUM_I * NUM_R)
#define IPUT_DNSE_C 5
#define DNSE_ACTV_C 1024
#define DNSE_OPUT_C 2
#define INIT_WEIGHTS_MAX 0.1

#define N_FREQ (2 * NUM_P)
#define N_SYS (N_FREQ * NUM_I) // 2000 * 128 = 256,000 个独立四振子系统
#define EPS_NORM 1.0e-15
#define FWD_SLICE 131072 // 隐藏层推理子分片（将激活显存稳定控制在 ~1 GB）

// simulation
#define MIN_NORM -1.0
#define MAX_NORM 1.0
#define MAX_AMPLITUDE 1.0
#define MAX_PHASE M_PI
#define MIN_OMEGA -5.0
#define MAX_OMEGA 30.0
#define MIN_omega 0.0
#define MID_omega 8.0e2
#define MAX_omega 5.0e3
#define MIN_MU 0.1
#define MAX_MU 10.0
#define MIN_ZETA 0.0
#define MAX_ZETA 0.1

#define MIN_M 0.001
#define MAX_M 0.1
#define MIN_K 4.0e3
#define MAX_K 1.0e4
#define MIN_C 0.0
#define MAX_C 0.4
#define MIN_Z 0.0
#define MAX_Z 0.1

#define A_CS 1.0e-5
#define E_Y 3.2e9
#define RHO_A 1.17e3
#define MIN_X 1.0e-1 // 最小单元间距 >= 0.1 m
#define VAL_LENGTH 4.6 // 总跨度 = 4.90 m = VAL_LENGTH+（NUM_R-1）*MIN_X

// files
#define OPUT_FILE   "Oput.csv"
#define PLOT_FILE   "Plot.tmp"
#define MODEL_FILE  "../model.bin"

//#define PLOTM

/* variables ----------------------------------------------------------------*/
    const std::complex<double> IMAG_I(0.0, 1.0); // 替代 C99 的 I

/* function prototypes ------------------------------------------------------*/
extern double gsl_rng_uniform_range(const gsl_rng *gsGen, double a, double b);
extern double gsl_rng_normal(const gsl_rng *gsGen, double mu, double sigma);

#endif
/* end of file --------------------------------------------------------------*/

