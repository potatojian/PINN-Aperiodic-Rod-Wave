/* header -------------------------------------------------------------------*/
/**
  * 文件名称：dense.h
  * 日    期：2025/08/26
  * 作    者：mrpotato
  * 简    述：
  */ 
#ifndef _dense_h
#define _dense_h

/* includes -----------------------------------------------------------------*/

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/
#define CHECK_CUDA(err) if(err != cudaSuccess){ \
    fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
    exit(EXIT_FAILURE);}

#define CHECK_CURAND(err) if(err != CURAND_STATUS_SUCCESS){ \
    fprintf(stderr, "cuRAND error\n"); exit(EXIT_FAILURE);}

#define CHECK_CUBLAS(err) if(err != CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr, "cuBLAS error\n"); exit(EXIT_FAILURE);}

#define CHECK_CUDNN(err) if(err != CUDNN_STATUS_SUCCESS){ \
    fprintf(stderr, "cuDNN error: %s\n", cudnnGetErrorString(err)); \
    exit(EXIT_FAILURE);}

/* variables ----------------------------------------------------------------*/

/* function prototypes ------------------------------------------------------*/
extern void nnExecuteModel(unsigned long Iter, curandGenerator_t cuGen,
        gsl_rng *gsGen);

#endif
/* end of file --------------------------------------------------------------*/
