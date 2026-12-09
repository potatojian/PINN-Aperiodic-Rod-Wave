/* header -------------------------------------------------------------------*/
/**
  * 文件名称：dense.c
  * 日    期：2025/02/05
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "analytical.h"
#include "matrix.h"
#include "dense.h"

/* typedef ------------------------------------------------------------------*/

/* define -------------------------------------------------------------------*/

/* variables ----------------------------------------------------------------*/
#define EXTERN_GLOBAL(name) \
    extern float h_w##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    extern float h_b##name[DNSE_ACTV_C]; \
    extern float h_Mw##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    extern float h_Mb##name[DNSE_ACTV_C]; \
    extern float h_Vw##name[DNSE_ACTV_C * DNSE_ACTV_C]; \
    extern float h_Vb##name[DNSE_ACTV_C];

extern float h_x[BATCH * IPUT_DNSE_C];
extern float h_w1[DNSE_ACTV_C * IPUT_DNSE_C];
extern float h_b1[DNSE_ACTV_C];
extern float h_Mw1[DNSE_ACTV_C * IPUT_DNSE_C];
extern float h_Mb1[DNSE_ACTV_C];
extern float h_Vw1[DNSE_ACTV_C * IPUT_DNSE_C];
extern float h_Vb1[DNSE_ACTV_C];
EXTERN_GLOBAL(2);EXTERN_GLOBAL(3);EXTERN_GLOBAL(4);
EXTERN_GLOBAL(5);EXTERN_GLOBAL(6);EXTERN_GLOBAL(7);
extern float h_w8[DNSE_OPUT_C * DNSE_ACTV_C];
extern float h_b8[DNSE_OPUT_C];
extern float h_Mw8[DNSE_OPUT_C * DNSE_ACTV_C];
extern float h_Mb8[DNSE_OPUT_C];
extern float h_Vw8[DNSE_OPUT_C * DNSE_ACTV_C];
extern float h_Vb8[DNSE_OPUT_C];
extern float h_y[BATCH * DNSE_OPUT_C];
extern float h_dy[BATCH * DNSE_OPUT_C];

extern uint64_t iter_b;
extern float beta1Pow, beta2Pow;

/* function prototypes ------------------------------------------------------*/
/* DNNLhandle */
__global__ void scaleUniformKernel(float *data, int n, float a, float b);
curandStatus_t curandGenerateUniformRange(curandGenerator_t cuGen,
        float *output, int n, float a, float b);
double gsl_rng_uniform_range(const gsl_rng *gsGen, double a, double b);
__global__ void addBiasKernel(float *z, float *b, int n, int c);
cublasStatus_t cublasDenseForward(cublasHandle_t cublasHandle, float *z,
        float *x, float *w, float *b, int n, int c, int h);

void printMatrix(float *data, uint32_t dim, uint32_t batch, uint32_t c,
                 uint32_t h, uint32_t w);
void fprintMatrix(FILE *fp, float *data, uint32_t dim, uint32_t batch,
                  uint32_t c, uint32_t h, uint32_t w);
void LoadModel(void);

/* public */
void ExecuteModel(uint64_t Iter, curandGenerator_t cuGen, gsl_rng *gsGen);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
/**
  * 函数功能：cuda内核缩放函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：把(0, 1]的随机数缩放到[a, b)
  */
__global__ void scaleUniformKernel(float *data, int n, float a, float b)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {data[idx] = a + (b-a) * data[idx];}
}

/**
  * 函数功能：CUDA GPU 按照均匀分布批量生成随机数
  * 输入参数：float a, float b（分布域的左端点和右端点）
  * 返 回 值：
  * 相关变量：
  * 说    明：无
  */
curandStatus_t curandGenerateUniformRange(curandGenerator_t cuGen,
        float *output, int n, float a, float b)
{
    curandStatus_t status = curandGenerateUniform(cuGen, output, n);
    if (status != CURAND_STATUS_SUCCESS) {return status;}
    else
    {
        int blockSize = 256;
        int gridSize = (n + blockSize - 1) / blockSize;
        scaleUniformKernel<<<gridSize, blockSize>>>(output, n, a, b);
        cudaError_t cudaErr = cudaDeviceSynchronize();
        if (cudaErr != cudaSuccess) {return CURAND_STATUS_INTERNAL_ERROR;}
        else {return CURAND_STATUS_SUCCESS;}
    }
}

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
  * 函数功能：cuda内核添加偏置函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：把一维偏置b添加到二维输出值z的每一个BATCH中
  */
__global__ void addBiasKernel(float *z, float *b, int n, int c)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * c;
    if (idx < total) {int j = idx % c; z[idx] = b[j];}
}

/**
  * 函数功能：CUDA GPU 正向全连接层推理
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：
  */
cublasStatus_t cublasDenseForward(cublasHandle_t cublasHandle, float *z,
        float *x, float *w, float *b, int n, int c, int h)
{
    int total = n * c; int blockSize = 256;
    int gridSize = (total + blockSize - 1) / blockSize;
    addBiasKernel<<<gridSize, blockSize>>>(z, b, n, c);
    cudaError_t cudaErr = cudaDeviceSynchronize();
    if (cudaErr != cudaSuccess) {return CUBLAS_STATUS_INTERNAL_ERROR;}
    const float alpha = 1.0f, beta = 1.0f;
    cublasStatus_t status = cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
        c, n, h, &alpha, w, h, x, h, &beta, z, c);
    return status;
}


/**
  * 函数功能：打印一个矩阵
  * 输入参数：float *data - 矩阵数据指针；
  *           uint32_t dim - 矩阵的维度；
  *           uint32_t batch - 批次大小；
  *           uint32_t c - 通道数量；
  *           uint32_t h - 高度（仅适用于3D和4D矩阵）；
  *           uint32_t w - 宽度（仅适用于3D和4D矩阵）；
  * 返 回 值：无
  * 相关变量：
  * 说    明：用于打印2D、3D或4D矩阵，添加分隔线和结构。
  */
void printMatrix(float *data, uint32_t dim, uint32_t batch, uint32_t c,
        uint32_t h, uint32_t w)
{
    printf("__________________________________________________________________"
           "______________\r\n");

    if(dim == 1)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            printf("%f //", data[in]);
            printf("\r\n======== Batch %u ========\r\n", in);
        }
    }
    else if(dim == 2)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                uint32_t index = in*c + ic;
                printf("%f //", data[index]);
            }
            printf("\r\n======== Batch %u ========\r\n", in);
        }
    }
    else if(dim == 3)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                for(uint32_t iw = 0; iw < w; iw++)
                {
                    uint32_t index = in*c*w + ic*w + iw;
                    printf("%f //", data[index]);
                }
                printf("\r\n");
            }
            printf("======== Batch %u ========\r\n", in); // 每个批次的分隔线
        }
    }
    else if(dim == 4)
    {
        for (uint32_t in = 0; in < batch; in++) {
            for (uint32_t ic = 0; ic < c; ic++) {
                for (uint32_t ih = 0; ih < h; ih++) {
                    for (uint32_t iw = 0; iw < w; iw++) {
                        uint32_t index = in*c*h*w + ic*h*w + ih*w + iw;
                        printf("%f ", data[index]);
                    }
                    printf("\r\n");
                }
                printf("---- Channel %u ----\r\n", ic); // 每个通道的分隔线
            }
            printf("======== Batch %u ========\r\n", in); // 每个批次的分隔线
        }
    }
    else
    {
        printf("error printing matrix!\r\n");
    }

    printf("__________________________________________________________________"
           "______________\r\n");
}

/**
  * 函数功能：将一个矩阵输出到文档
  * 输入参数：FILE *fp - 输出文件指针；float *data - 矩阵数据指针；
  *           uint32_t dim - 矩阵的维度；uint32_t batch - 批次大小；
  *           uint32_t c - 通道数量；uint32_t h - 高度（仅适用于3D和4D矩阵）；
  *           uint32_t w - 宽度（仅适用于3D和4D矩阵）；
  * 返 回 值：无
  * 相关变量：
  * 说    明：用于将 2D、3D 或 4D 矩阵写入指定的文件流
  */
void fprintMatrix(FILE *fp, float *data, uint32_t dim, uint32_t batch,
        uint32_t c, uint32_t h, uint32_t w)
{
    if (fp == NULL) {
        printf("Error: File pointer is NULL!\n");
        return;
    }

    fprintf(fp, "_____________________________________________________________"
            "___________________\r\n");

    if(dim == 1)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            fprintf(fp, "%8.4f ", data[in]);
            fprintf(fp, "\r\n======== Batch %u ========\r\n", in);
        }
    }
    else if(dim == 2)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                uint32_t index = in*c+ ic;
                fprintf(fp, "%8.4f ", data[index]);
            }
            fprintf(fp, "\r\n======== Batch %u ========\r\n", in);
        }
    }
    else if(dim == 3)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                for(uint32_t iw = 0; iw < w; iw++)
                {
                    uint32_t index = in*c*w+ ic*w + iw;
                    fprintf(fp, "%8.4f ", data[index]);
                }
                fprintf(fp, "\r\n");
            }
            fprintf(fp, "======== Batch %u ========\r\n", in);
        }
    }
    else if(dim == 4)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                for(uint32_t ih = 0; ih < h; ih++)
                {
                    for(uint32_t iw = 0; iw < w; iw++)
                    {
                        uint32_t index = in*c*h*w+ ic*h*w + ih*w + iw;
                        fprintf(fp, "%8.4f ", data[index]);
                    }
                    fprintf(fp, "\r\n");
                }
                fprintf(fp, "---- Channel %u ----\r\n", ic);
            }
            fprintf(fp, "======== Batch %u ========\r\n", in);
        }
    }
    else
    {
        fprintf(fp, "error printing matrix!\r\n");
    }

    fprintf(fp, "_____________________________________________________________"
            "___________________\r\n");
}

/**
  * 函数功能：加载现有的Model参数
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：
  */
void LoadModel(void)
{
    FILE *fp = NULL;
    const char *filename = MODEL_FILE;
    fp = fopen(filename, "rb");
    if(fp == NULL){printf("error opening model file!\r\n");}

    fread(h_w1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fread(h_b1, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b2, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b3, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b4, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b5, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b6, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_b7, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_w8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fread(h_b8, sizeof(float), DNSE_OPUT_C, fp);

    fread(h_Mw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fread(h_Mb1, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb2, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb3, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb4, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb5, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb6, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Mb7, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Mw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fread(h_Mb8, sizeof(float), DNSE_OPUT_C, fp);

    fread(h_Vw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fread(h_Vb1, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb2, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb3, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb4, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb5, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb6, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fread(h_Vb7, sizeof(float), DNSE_ACTV_C, fp);
    fread(h_Vw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fread(h_Vb8, sizeof(float), DNSE_OPUT_C, fp);

    fread(&beta1Pow, sizeof(float), 1, fp);
    fread(&beta2Pow, sizeof(float), 1, fp);
    fread(&iter_b, sizeof(uint64_t), 1, fp);

    int ModelFileClose;
    ModelFileClose = fclose(fp);
    if(ModelFileClose == 0){printf("model file has been closed~\r\n");}
    else{printf("error closing model file!\r\n");}
}

/**
  * 函数功能：执行Model仿真
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：
  */
void ExecuteModel(uint64_t Iter, curandGenerator_t cuGen, gsl_rng *gsGen)
{
/*------------------- 初始化神经网络模型 ------------------------------------*/
    // init cuBLAS/cuDNN
    cublasHandle_t cublasHandle;
    cudnnHandle_t cudnnHandle;
    CHECK_CUBLAS(cublasCreate(&cublasHandle));
    CHECK_CUDNN(cudnnCreate(&cudnnHandle));
    /*----------------- Forward Pass ----------------------------------------*/
#define INIT_MEM(name) \
float *d_w##name, *d_b##name, *d_z##name, *d_h##name; \
float *d_Mw##name, *d_Mb##name, *d_Vw##name, *d_Vb##name; \
CHECK_CUDA(cudaMalloc((void**)&d_w##name, \
DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CURAND(curandGenerateUniformRange(cuGen, d_w##name, \
DNSE_ACTV_C*DNSE_ACTV_C, -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX)); \
CHECK_CUDA(cudaMalloc((void**)&d_b##name, DNSE_ACTV_C*sizeof(float))); \
CHECK_CURAND(curandGenerateUniformRange(cuGen, d_b##name, DNSE_ACTV_C, \
-INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX)); \
CHECK_CUDA(cudaMalloc((void**)&d_z##name, BATCH*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_h##name, BATCH*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_Mw##name, \
DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMemset(d_Mw##name, 0, DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_Mb##name, DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMemset(d_Mb##name, 0, DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_Vw##name, \
DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMemset(d_Vw##name, 0, DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_Vb##name, DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMemset(d_Vb##name, 0, DNSE_ACTV_C*sizeof(float))); \

#define INIT_TANH(name) \
cudnnTensorDescriptor_t z##name##Desc; \
CHECK_CUDNN(cudnnCreateTensorDescriptor(&z##name##Desc)); \
CHECK_CUDNN(cudnnSetTensor4dDescriptor(z##name##Desc, CUDNN_TENSOR_NCHW, \
CUDNN_DATA_FLOAT, BATCH, DNSE_ACTV_C, 1, 1)); \
cudnnActivationDescriptor_t tanh##name##Desc; \
CHECK_CUDNN(cudnnCreateActivationDescriptor(&tanh##name##Desc)); \
CHECK_CUDNN(cudnnSetActivationDescriptor(tanh##name##Desc, \
CUDNN_ACTIVATION_TANH, CUDNN_PROPAGATE_NAN, 0.0));

#define CPY_LOAD(name) \
CHECK_CUDA(cudaMemcpy(d_w##name, h_w##name, sizeof(h_w##name), \
cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_b##name, h_b##name, sizeof(h_b##name), \
cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_Mw##name, h_Mw##name, sizeof(h_Mw##name), \
cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_Mb##name, h_Mb##name, sizeof(h_Mb##name), \
cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_Vw##name, h_Vw##name, sizeof(h_Vw##name), \
cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_Vb##name, h_Vb##name, sizeof(h_Vb##name), \
cudaMemcpyHostToDevice));

    // layer1
    float *d_x, *d_w1, *d_b1, *d_Mw1, *d_Mb1, *d_Vw1, *d_Vb1, *d_z1, *d_h1;
    CHECK_CUDA(cudaMalloc((void**)&d_x, BATCH*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(
            cudaMalloc((void**)&d_w1,DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CURAND(curandGenerateUniformRange(cuGen,d_w1,DNSE_ACTV_C*IPUT_DNSE_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
    CHECK_CUDA(cudaMalloc((void**)&d_b1, DNSE_ACTV_C*sizeof(float)));
    CHECK_CURAND(curandGenerateUniformRange(cuGen, d_b1, DNSE_ACTV_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
    CHECK_CUDA(cudaMalloc((void**)&d_z1, BATCH*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_h1, BATCH*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Mw1,
            DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Mw1, 0, DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Mb1, DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Mb1, 0, DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Vw1,
            DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Vw1, 0, DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Vb1, DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Vb1, 0, DNSE_ACTV_C*sizeof(float)));

    const float alpha = 1.0f, beta = 0.0f;INIT_TANH(1);
    INIT_MEM(2);INIT_TANH(2); INIT_MEM(3);INIT_TANH(3);
    INIT_MEM(4);INIT_TANH(4); INIT_MEM(5);INIT_TANH(5);
    INIT_MEM(6);INIT_TANH(6); INIT_MEM(7);INIT_TANH(7);

    // layer8
    float *d_w8, *d_b8, *d_Mw8, *d_Mb8, *d_Vw8, *d_Vb8, *d_z8;
    CHECK_CUDA(
            cudaMalloc((void**)&d_w8,DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CURAND(curandGenerateUniformRange(cuGen,d_w8,DNSE_OPUT_C*DNSE_ACTV_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
    CHECK_CUDA(cudaMalloc((void**)&d_b8, DNSE_OPUT_C*sizeof(float)));
    CHECK_CURAND(curandGenerateUniformRange(cuGen, d_b8, DNSE_OPUT_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
    CHECK_CUDA(cudaMalloc((void**)&d_z8, BATCH*DNSE_OPUT_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Mw8,
            DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Mw8, 0, DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Mb8, DNSE_OPUT_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Mb8, 0, DNSE_OPUT_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Vw8,
            DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Vw8, 0, DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_Vb8, DNSE_OPUT_C*sizeof(float)));
    CHECK_CUDA(cudaMemset(d_Vb8, 0, DNSE_OPUT_C*sizeof(float)));

    LoadModel();
    CPY_LOAD(1);CPY_LOAD(2);CPY_LOAD(3);CPY_LOAD(4);
    CPY_LOAD(5);CPY_LOAD(6);CPY_LOAD(7);CPY_LOAD(8);

/*--------------------执行神经网络模型---------------------------------------*/
#define NORM(x, lo, hi) (2.0f * (((x) - (lo)) / ((hi) - (lo))) - 1.0f)

#define EXEC_DNSE(name, next) \
CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z##name, d_h##next, \
d_w##name, d_b##name, BATCH, DNSE_ACTV_C, DNSE_ACTV_C));

#define EXEC_TANH(name) \
CHECK_CUDNN(cudnnActivationForward(cudnnHandle, tanh##name##Desc, &alpha, \
z##name##Desc, d_z##name, &beta, z##name##Desc, d_h##name));

    FILE *fp = NULL;
    const char *OputFile = OPUT_FILE;
    fp = fopen(OputFile, "w");
    if(fp == NULL){printf("error opening output file!\r\n");}

#ifdef PLOT_ANA_MU
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_A[LINE_P], b1_P[LINE_P], f2_A[LINE_P], f2_P[LINE_P];
    double mu_p[LINE_P] = {0.1, 0.5, 1.0, 5.0, 10.0};
    double zeta_p[LINE_P] = {PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA};
    double omega_p = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            double b1_R, b1_I, f2_R, f2_I;
            int status = analyticalSol(b2_Rp, b2_Ip, omega_p, mu_p[j],
                    zeta_p[j], &b1_R, &b1_I, &f2_R, &f2_I);
            if (status != 1){printf("Error in analyticalSol at Plot");}
            std::complex<double> f2;
            f2 = std::complex<double>(f2_R, f2_I);
            f2_A[j] = std::abs(f2);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            f2_A[0], f2_A[1], f2_A[2], f2_A[3], f2_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$mu$=10.0', \
        '%s' using 1:5 w l ls 4 t '$mu$=5.0', \
        '%s' using 1:4 w l ls 3 t '$mu$=1.0', \
        '%s' using 1:3 w l ls 2 t '$mu$=0.5', \
        '%s' using 1:2 w l ls 1 t '$mu$=0.1'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -2 Left bottom right",
    "set output 'ANA_MU.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [0.0:1.2]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics 0.0, 0.1, 1.2 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NNA_MU
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_B[LINE_P], b1_D[LINE_P], f2_B[LINE_P], f2_D[LINE_P], f2_A[LINE_P];
    double mu_p[LINE_P] = {0.1, 0.5, 1.0, 5.0, 10.0};
    double zeta_p[LINE_P] = {PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA};
    double omega_p = 0.0, f1_Rp = 1.0, f1_Ip = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            h_x[0] = (float)(b2_Rp);
            h_x[1] = (float)(-b2_Ip);
            h_x[2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
            h_x[3] = (float)NORM(mu_p[j], MIN_MU, MAX_MU);
            h_x[4] = (float)NORM(zeta_p[j], MIN_ZETA, MAX_ZETA);

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));

            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));
            float ym_B = (float)h_y[0];
            float ym_D = (float)h_y[1];

            int status = analyticalRcovr((double)omega_p, (double)mu_p[j],
                (double)zeta_p[j], (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp, (double)(-b2_Ip), (double)ym_B, (double)ym_D,
                &b1_B[j], &b1_D[j], &f2_B[j], &f2_D[j]);
            if (status != 1){printf("Error in analyticalRecover at Plot");}
            std::complex<double> f2;
            f2 = std::complex<double>(f2_B[j], -f2_D[j]);
            f2_A[j] = std::abs(f2);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            f2_A[0], f2_A[1], f2_A[2], f2_A[3], f2_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$mu$=10.0', \
        '%s' using 1:5 w l ls 4 t '$mu$=5.0', \
        '%s' using 1:4 w l ls 3 t '$mu$=1.0', \
        '%s' using 1:3 w l ls 2 t '$mu$=0.5', \
        '%s' using 1:2 w l ls 1 t '$mu$=0.1'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -2 Left bottom right",
    "set output 'NNA_MU.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [0.0:1.2]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics 0.0, 0.1, 1.2 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ERR_MU
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_B[LINE_P], b1_D[LINE_P], f2_B[LINE_P], f2_D[LINE_P], err_A[LINE_P];
    double mu_p[LINE_P] = {0.1, 0.5, 1.0, 5.0, 10.0};
    double zeta_p[LINE_P] = {PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA, PLOT_ZETA};
    double omega_p = 0.0, f1_Rp = 1.0, f1_Ip = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            double b1_R, b1_I, f2_R, f2_I;
            int status = analyticalSol(b2_Rp, b2_Ip, omega_p, mu_p[j],
                    zeta_p[j], &b1_R, &b1_I, &f2_R, &f2_I);
            if (status != 1){printf("Error in analyticalSol at Plot");}
            std::complex<double> f2a;
            f2a = std::complex<double>(f2_R, f2_I);

            h_x[0] = (float)(b2_Rp);
            h_x[1] = (float)(-b2_Ip);
            h_x[2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
            h_x[3] = (float)NORM(mu_p[j], MIN_MU, MAX_MU);
            h_x[4] = (float)NORM(zeta_p[j], MIN_ZETA, MAX_ZETA);

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));

            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));
            float ym_B = (float)h_y[0];
            float ym_D = (float)h_y[1];

            status = analyticalRcovr((double)omega_p, (double)mu_p[j],
                (double)zeta_p[j], (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp, (double)(-b2_Ip), (double)ym_B, (double)ym_D,
                &b1_B[j], &b1_D[j], &f2_B[j], &f2_D[j]);
            if (status != 1){printf("Error in analyticalRecover at Plot");}
            std::complex<double> f2n;
            f2n = std::complex<double>(f2_B[j], -f2_D[j]);
            err_A[j] = std::abs(f2a) - std::abs(f2n);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            err_A[0], err_A[1], err_A[2], err_A[3], err_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$mu$=10.0', \
        '%s' using 1:5 w l ls 4 t '$mu$=5.0', \
        '%s' using 1:4 w l ls 3 t '$mu$=1.0', \
        '%s' using 1:3 w l ls 2 t '$mu$=0.5', \
        '%s' using 1:2 w l ls 1 t '$mu$=0.1'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -2 Left bottom right",
    "set output 'ERR_MU.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [-0.02:0.02]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics -0.02, 0.004, 0.02 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ANA_ZETA
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_A[LINE_P], b1_P[LINE_P], f2_A[LINE_P], f2_P[LINE_P];
    double mu_p[LINE_P] = {PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU};
    double zeta_p[LINE_P] = {0.0, 0.03, 0.05, 0.07, 0.09};
    double omega_p = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            double b1_R, b1_I, f2_R, f2_I;
            int status = analyticalSol(b2_Rp, b2_Ip, omega_p, mu_p[j],
                    zeta_p[j], &b1_R, &b1_I, &f2_R, &f2_I);
            if (status != 1){printf("Error in analyticalSol at Plot");}
            std::complex<double> f2;
            f2 = std::complex<double>(f2_R, f2_I);
            f2_A[j] = std::abs(f2);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            f2_A[0], f2_A[1], f2_A[2], f2_A[3], f2_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$zeta$=0.09', \
        '%s' using 1:5 w l ls 4 t '$zeta$=0.07', \
        '%s' using 1:4 w l ls 3 t '$zeta$=0.05', \
        '%s' using 1:3 w l ls 2 t '$zeta$=0.03', \
        '%s' using 1:2 w l ls 1 t '$zeta$=0.0'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -4 Left bottom right",
    "set output 'ANA_ZETA.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [0.0:1.2]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics 0.0, 0.1, 1.2 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NNA_ZETA
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_B[LINE_P], b1_D[LINE_P], f2_B[LINE_P], f2_D[LINE_P], f2_A[LINE_P];
    double mu_p[LINE_P] = {PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU};
    double zeta_p[LINE_P] = {0.0, 0.03, 0.05, 0.07, 0.09};
    double omega_p = 0.0, f1_Rp = 1.0, f1_Ip = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            h_x[0] = (float)(b2_Rp);
            h_x[1] = (float)(-b2_Ip);
            h_x[2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
            h_x[3] = (float)NORM(mu_p[j], MIN_MU, MAX_MU);
            h_x[4] = (float)NORM(zeta_p[j], MIN_ZETA, MAX_ZETA);

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));

            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));
            float ym_B = (float)h_y[0];
            float ym_D = (float)h_y[1];

            int status = analyticalRcovr((double)omega_p,(double)mu_p[j],
                (double)zeta_p[j], (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp, (double)(-b2_Ip), (double)ym_B, (double)ym_D,
                &b1_B[j], &b1_D[j], &f2_B[j], &f2_D[j]);
            if (status != 1){printf("Error in analyticalRecover at Plot");}
            std::complex<double> f2;
            f2 = std::complex<double>(f2_B[j], -f2_D[j]);
            f2_A[j] = std::abs(f2);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            f2_A[0], f2_A[1], f2_A[2], f2_A[3], f2_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$zeta$=0.09', \
        '%s' using 1:5 w l ls 4 t '$zeta$=0.07', \
        '%s' using 1:4 w l ls 3 t '$zeta$=0.05', \
        '%s' using 1:3 w l ls 2 t '$zeta$=0.03', \
        '%s' using 1:2 w l ls 1 t '$zeta$=0.0'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -4 Left bottom right",
    "set output 'NNA_ZETA.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [0.0:1.2]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics 0.0, 0.1, 1.2 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ERR_ZETA
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double b1_B[LINE_P], b1_D[LINE_P], f2_B[LINE_P], f2_D[LINE_P], err_A[LINE_P];
    double mu_p[LINE_P] = {PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU, PLOT_MU};
    double zeta_p[LINE_P] = {0.0, 0.03, 0.05, 0.07, 0.09};
    double omega_p = 0.0, f1_Rp = 1.0, f1_Ip = 0.0, b2_Rp = 0.0, b2_Ip = 0.0;

    for (int i = 0; i < (2*RESOLUTION_P); ++ i)
    {
        if (i < RESOLUTION_P)
        {omega_p = PLOT_MIN_OMEGA + i*(PLOT_MID_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_P;}
        else
        {omega_p = PLOT_MID_OMEGA+(i-RESOLUTION_P)*(PLOT_MAX_OMEGA-PLOT_MID_OMEGA)/RESOLUTION_P;}
        for (int j = 0; j < LINE_P; ++ j)
        {
            double b1_R, b1_I, f2_R, f2_I;
            int status = analyticalSol(b2_Rp, b2_Ip, omega_p, mu_p[j],
                    zeta_p[j], &b1_R, &b1_I, &f2_R, &f2_I);
            if (status != 1){printf("Error in analyticalSol at Plot");}
            std::complex<double> f2a;
            f2a = std::complex<double>(f2_R, f2_I);

            h_x[0] = (float)(b2_Rp);
            h_x[1] = (float)(-b2_Ip);
            h_x[2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
            h_x[3] = (float)NORM(mu_p[j], MIN_MU, MAX_MU);
            h_x[4] = (float)NORM(zeta_p[j], MIN_ZETA, MAX_ZETA);

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));

            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));
            float ym_B = (float)h_y[0];
            float ym_D = (float)h_y[1];

            status = analyticalRcovr((double)omega_p, (double)mu_p[j],
                (double)zeta_p[j], (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp, (double)(-b2_Ip), (double)ym_B, (double)ym_D,
                &b1_B[j], &b1_D[j], &f2_B[j], &f2_D[j]);
            if (status != 1){printf("Error in analyticalRecover at Plot");}
            std::complex<double> f2n;
            f2n = std::complex<double>(f2_B[j], -f2_D[j]);
            err_A[j] = std::abs(f2a) - std::abs(f2n);
        }
        
        fprintf(fp1,"%.9lf %.9lf %.9lf %.9lf %.9lf %.9lf\n", omega_p,
            err_A[0], err_A[1], err_A[2], err_A[3], err_A[4]);
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:6 w l ls 5 t '$zeta$=0.09', \
        '%s' using 1:5 w l ls 4 t '$zeta$=0.07', \
        '%s' using 1:4 w l ls 3 t '$zeta$=0.05', \
        '%s' using 1:3 w l ls 2 t '$zeta$=0.03', \
        '%s' using 1:2 w l ls 1 t '$zeta$=0.0'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
    "set zeroaxis",
    "set key opaque box width -4 Left bottom right",
    "set output 'ERR_ZETA.svg'",
    "set xlabel 'Nondimensionalized Frequency $Omega$'",
    "set ylabel 'Amplitude ratio'",
    "f(x) = (x <= 1) ? 0.4*x : 0.4 + 0.025*(x-1)",
    "f_inv(u) = (u <= 0.4) ? 2.5*u : 1.0 + 40.0*(u-0.4)",
    "set nonlinear x via f(x) inverse f_inv(x)",
    "set xrange [0.0:25.0]",
    "set yrange [-0.005:0.005]",
    "set xtics ('0' 0, '0.2' 0.2, '0.4' 0.4, '0.6' 0.6, '0.8' 0.8, '1' 1, \
       '5' 5, '10' 10, '15' 15, '20' 20, '25' 25) nomirror",
    "set ytics -0.005, 0.001, 0.005 nomirror",
    "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
    "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
    "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
    "set style line 4 lt 1 lw 2 lc rgb '#3498DB'",
    "set style line 5 lt 1 lw 2 lc rgb '#2ECC71'",
    "set arrow from 1, graph 0 to 1, graph 1 nohead dt 2 lw 1 lc rgb 'black'",
    commandInput,
    "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NN_BF2 //set BATCH = 4
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double mu_p = PLOT_MU, zeta_p = PLOT_ZETA, omega_p = 0.0;
    double f1_Rp = 1.0f, f1_Ip = 0.0f, b2_Pp = 0.0f, b2_Ap = 1.0f;
    double b2_Rp[BATCH], b2_Ip[BATCH];
    double b1_Rp[BATCH], b1_Ip[BATCH], f2_Rp[BATCH], f2_Ip[BATCH];
    double b1_B[BATCH], b1_D[BATCH], f2_B[BATCH], f2_D[BATCH];

    for (int O = 0; O < RESOLUTION_O; ++ O)
    {
        omega_p = PLOT_MIN_OMEGA+O*(PLOT_MAX_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_O;
        for (int P = 0; P < RESOLUTION_P; ++ P)
        {
            b2_Pp = 2*P*MAX_PHASE/RESOLUTION_P-MAX_PHASE;
            for (int k = 0; k < BATCH; ++ k)
            {
                b2_Ap = k*1.0f/(BATCH-1);
                b2_Rp[k] = b2_Ap*cos(b2_Pp);
                b2_Ip[k] = b2_Ap*sin(b2_Pp);

                int offset = k * IPUT_DNSE_C;
                h_x[offset + 0] = (float)(b2_Rp[k]);
                h_x[offset + 1] = (float)(-b2_Ip[k]);
                h_x[offset + 2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
                h_x[offset + 3] = (float)NORM(mu_p, MIN_MU, MAX_MU);
                h_x[offset + 4] = (float)NORM(zeta_p, MIN_ZETA, MAX_ZETA);
            }

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));
            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));

            fprintf(fp1,"%.9f %.9f ", omega_p, b2_Pp);
            for (int k = 0; k < BATCH; ++ k)
            {
                int offset = k * DNSE_OPUT_C;
                float ym_B = (float)h_y[offset + 0];
                float ym_D = (float)h_y[offset + 1];

                int status = analyticalRcovr((double)omega_p, (double)mu_p,
                (double)zeta_p, (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp[k], (double)(-b2_Ip[k]), (double)ym_B, (double)ym_D,
                &b1_B[k], &b1_D[k], &f2_B[k], &f2_D[k]);

                b1_Rp[k] = b1_B[k];
                b1_Ip[k] = (-b1_D[k]);
                f2_Rp[k] = f2_B[k];
                f2_Ip[k] = (-f2_D[k]);
                fprintf(fp1,"%.9f ", f2_Rp[k]);
            }
            fprintf(fp1,"\n");
        }
        fprintf(fp1,"\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "splot '%s' using 1:2:3 w l t 'b2_{Amp}=0.00', \
        '%s' using 1:2:4 w l t 'b2_{Amp}=0.33', \
        '%s' using 1:2:5 w l t 'b2_{Amp}=0.66', \
        '%s' using 1:2:6 w l t 'b2_{Amp}=1.00'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set output 'NN_BF2.svg'",
        "set key box width -3 Left top right",
        "set xlabel '{/Symbol W}'",
        "set ylabel 'b2_P'",
        "set zlabel 'f2_R'",
        "set xrange [0.0:25.0]",
        "set yrange [-4.0:4.0]",
        "set zrange [-1.5:1.5]",
        "set xyplane 0.1",
        "set hidden3d",
        "set linetype 1 lc rgb '#377EB8'",
        "set linetype 2 lc rgb '#A65628'",
        "set linetype 3 lc rgb '#E41A1C'",
        "set linetype 4 lc rgb '#00CED1'",
        "set linetype 5 lc rgb '#4DAF4A'",
        "set linetype 6 lc rgb '#984EA3'",
        "set linetype 7 lc rgb '#FF7F00'",
        "set linetype 8 lc rgb '#999999'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NN_DF2 //set BATCH = 4
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double mu_p = PLOT_MU, zeta_p = PLOT_ZETA, omega_p = 0.0;
    double f1_Rp = 1.0f, f1_Ip = 0.0f, b2_Pp = 0.0f, b2_Ap = 1.0f;
    double b2_Rp[BATCH], b2_Ip[BATCH];
    double b1_Rp[BATCH], b1_Ip[BATCH], f2_Rp[BATCH], f2_Ip[BATCH];
    double b1_B[BATCH], b1_D[BATCH], f2_B[BATCH], f2_D[BATCH];

    for (int O = 0; O < RESOLUTION_O; ++ O)
    {
        omega_p = PLOT_MIN_OMEGA+O*(PLOT_MAX_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_O;
        for (int P = 0; P < RESOLUTION_P; ++ P)
        {
            b2_Pp = 2*P*MAX_PHASE/RESOLUTION_P-MAX_PHASE;
            for (int k = 0; k < BATCH; ++ k)
            {
                b2_Ap = k*1.0f/(BATCH-1);
                b2_Rp[k] = b2_Ap*cos(b2_Pp);
                b2_Ip[k] = b2_Ap*sin(b2_Pp);

                int offset = k * IPUT_DNSE_C;
                h_x[offset + 0] = (float)(b2_Rp[k]);
                h_x[offset + 1] = (float)(-b2_Ip[k]);
                h_x[offset + 2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
                h_x[offset + 3] = (float)NORM(mu_p, MIN_MU, MAX_MU);
                h_x[offset + 4] = (float)NORM(zeta_p, MIN_ZETA, MAX_ZETA);
            }

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));
            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));

            fprintf(fp1,"%.9f %.9f ", omega_p, b2_Pp);
            for (int k = 0; k < BATCH; ++ k)
            {
                int offset = k * DNSE_OPUT_C;
                float ym_B = (float)h_y[offset + 0];
                float ym_D = (float)h_y[offset + 1];

                int status = analyticalRcovr((double)omega_p, (double)mu_p,
                (double)zeta_p, (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp[k], (double)(-b2_Ip[k]), (double)ym_B, (double)ym_D,
                &b1_B[k], &b1_D[k], &f2_B[k], &f2_D[k]);

                b1_Rp[k] = b1_B[k];
                b1_Ip[k] = (-b1_D[k]);
                f2_Rp[k] = f2_B[k];
                f2_Ip[k] = (-f2_D[k]);
                fprintf(fp1,"%.9f ", f2_Ip[k]);
            }
            fprintf(fp1,"\n");
        }
        fprintf(fp1,"\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "splot '%s' using 1:2:3 w l t 'b2_{Amp}=0.00', \
        '%s' using 1:2:4 w l t 'b2_{Amp}=0.33', \
        '%s' using 1:2:5 w l t 'b2_{Amp}=0.66', \
        '%s' using 1:2:6 w l t 'b2_{Amp}=1.00'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set output 'NN_DF2.svg'",
        "set key box width -3 Left top right",
        "set xlabel '{/Symbol W}'",
        "set ylabel 'b2_P'",
        "set zlabel 'f2_R'",
        "set xrange [0.0:25.0]",
        "set yrange [-4.0:4.0]",
        "set zrange [-1.5:1.5]",
        "set xyplane 0.1",
        "set hidden3d",
        "set linetype 1 lc rgb '#377EB8'",
        "set linetype 2 lc rgb '#A65628'",
        "set linetype 3 lc rgb '#E41A1C'",
        "set linetype 4 lc rgb '#00CED1'",
        "set linetype 5 lc rgb '#4DAF4A'",
        "set linetype 6 lc rgb '#984EA3'",
        "set linetype 7 lc rgb '#FF7F00'",
        "set linetype 8 lc rgb '#999999'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ERR_BF2 //set BATCH = 4
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double mu_p = PLOT_MU, zeta_p = PLOT_ZETA, omega_p = 0.0;
    double f1_Rp = 1.0f, f1_Ip = 0.0f, b2_Pp = 0.0f, b2_Ap = 1.0f;
    double b2_Rp[BATCH], b2_Ip[BATCH];
    double b1_Rp[BATCH], b1_Ip[BATCH], f2_Rp[BATCH], f2_Ip[BATCH];
    double b1_B[BATCH], b1_D[BATCH], f2_B[BATCH], f2_D[BATCH];
    double b1_Ra[BATCH], b1_Ia[BATCH], f2_Ra[BATCH], f2_Ia[BATCH];

    for (int O = 0; O < RESOLUTION_O; ++ O)
    {
        omega_p = PLOT_MIN_OMEGA+O*(PLOT_MAX_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_O;
        for (int P = 0; P < RESOLUTION_P; ++ P)
        {
            b2_Pp = 2*P*MAX_PHASE/RESOLUTION_P-MAX_PHASE;
            for (int k = 0; k < BATCH; ++ k)
            {
                b2_Ap = k*1.0f/(BATCH-1);
                b2_Rp[k] = b2_Ap*cos(b2_Pp);
                b2_Ip[k] = b2_Ap*sin(b2_Pp);

                int offset = k * IPUT_DNSE_C;
                h_x[offset + 0] = (float)(b2_Rp[k]);
                h_x[offset + 1] = (float)(-b2_Ip[k]);
                h_x[offset + 2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
                h_x[offset + 3] = (float)NORM(mu_p, MIN_MU, MAX_MU);
                h_x[offset + 4] = (float)NORM(zeta_p, MIN_ZETA, MAX_ZETA);
            }

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));
            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));

            fprintf(fp1,"%.9f %.9f ", omega_p, b2_Pp);
            for (int k = 0; k < BATCH; ++ k)
            {
                int offset = k * DNSE_OPUT_C;
                float ym_B = (float)h_y[offset + 0];
                float ym_D = (float)h_y[offset + 1];

                int status = analyticalSol((double)b2_Rp[k], (double)b2_Ip[k],
                    (double)omega_p, (double)mu_p, (double)zeta_p,
                    &b1_Ra[k], &b1_Ia[k], &f2_Ra[k], &f2_Ia[k]);

                status = analyticalRcovr((double)omega_p, (double)mu_p,
                (double)zeta_p, (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp[k], (double)(-b2_Ip[k]), (double)ym_B, (double)ym_D,
                &b1_B[k], &b1_D[k], &f2_B[k], &f2_D[k]);

                b1_Rp[k] = b1_B[k] - b1_Ra[k];
                b1_Ip[k] = (-b1_D[k]) - b1_Ia[k];
                f2_Rp[k] = f2_B[k] - f2_Ra[k];
                f2_Ip[k] = (-f2_D[k]) - f2_Ia[k];
                fprintf(fp1,"%.9f ", f2_Rp[k]);
            }
            fprintf(fp1,"\n");
        }
        fprintf(fp1,"\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "splot '%s' using 1:2:3 w l t 'b2_{Amp}=0.00', \
        '%s' using 1:2:4 w l t 'b2_{Amp}=0.33', \
        '%s' using 1:2:5 w l t 'b2_{Amp}=0.66', \
        '%s' using 1:2:6 w l t 'b2_{Amp}=1.00'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set output 'ERR_BF2.svg'",
        "set key box width -3 Left top right",
        "set xlabel '{/Symbol W}'",
        "set ylabel 'b2_P'",
        "set zlabel 'f2_R'",
        "set xrange [0.0:25.0]",
        "set yrange [-4.0:4.0]",
        "set zrange [-0.01:0.01]",
        "set xyplane 0.1",
        "set hidden3d",
        "set linetype 1 lc rgb '#377EB8'",
        "set linetype 2 lc rgb '#A65628'",
        "set linetype 3 lc rgb '#E41A1C'",
        "set linetype 4 lc rgb '#00CED1'",
        "set linetype 5 lc rgb '#4DAF4A'",
        "set linetype 6 lc rgb '#984EA3'",
        "set linetype 7 lc rgb '#FF7F00'",
        "set linetype 8 lc rgb '#999999'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ERR_DF2 //set BATCH = 4
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double mu_p = PLOT_MU, zeta_p = PLOT_ZETA, omega_p = 0.0;
    double f1_Rp = 1.0f, f1_Ip = 0.0f, b2_Pp = 0.0f, b2_Ap = 1.0f;
    double b2_Rp[BATCH], b2_Ip[BATCH];
    double b1_Rp[BATCH], b1_Ip[BATCH], f2_Rp[BATCH], f2_Ip[BATCH];
    double b1_B[BATCH], b1_D[BATCH], f2_B[BATCH], f2_D[BATCH];
    double b1_Ra[BATCH], b1_Ia[BATCH], f2_Ra[BATCH], f2_Ia[BATCH];

    for (int O = 0; O < RESOLUTION_O; ++ O)
    {
        omega_p = PLOT_MIN_OMEGA+O*(PLOT_MAX_OMEGA-PLOT_MIN_OMEGA)/RESOLUTION_O;
        for (int P = 0; P < RESOLUTION_P; ++ P)
        {
            b2_Pp = 2*P*MAX_PHASE/RESOLUTION_P-MAX_PHASE;
            for (int k = 0; k < BATCH; ++ k)
            {
                b2_Ap = k*1.0f/(BATCH-1);
                b2_Rp[k] = b2_Ap*cos(b2_Pp);
                b2_Ip[k] = b2_Ap*sin(b2_Pp);

                int offset = k * IPUT_DNSE_C;
                h_x[offset + 0] = (float)(b2_Rp[k]);
                h_x[offset + 1] = (float)(-b2_Ip[k]);
                h_x[offset + 2] = (float)NORM(omega_p, MIN_OMEGA, MAX_OMEGA);
                h_x[offset + 3] = (float)NORM(mu_p, MIN_MU, MAX_MU);
                h_x[offset + 4] = (float)NORM(zeta_p, MIN_ZETA, MAX_ZETA);
            }

            // 执行Forward
            CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
                BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
            EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
            EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
            EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
            CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
                BATCH, DNSE_OPUT_C, DNSE_ACTV_C));
            CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));

            fprintf(fp1,"%.9f %.9f ", omega_p, b2_Pp);
            for (int k = 0; k < BATCH; ++ k)
            {
                int offset = k * DNSE_OPUT_C;
                float ym_B = (float)h_y[offset + 0];
                float ym_D = (float)h_y[offset + 1];

                int status = analyticalSol((double)b2_Rp[k], (double)b2_Ip[k],
                    (double)omega_p, (double)mu_p, (double)zeta_p,
                    &b1_Ra[k], &b1_Ia[k], &f2_Ra[k], &f2_Ia[k]);

                status = analyticalRcovr((double)omega_p, (double)mu_p,
                (double)zeta_p, (double)f1_Rp, (double)(-f1_Ip),
                (double)b2_Rp[k], (double)(-b2_Ip[k]), (double)ym_B, (double)ym_D,
                &b1_B[k], &b1_D[k], &f2_B[k], &f2_D[k]);

                b1_Rp[k] = b1_B[k] - b1_Ra[k];
                b1_Ip[k] = (-b1_D[k]) - b1_Ia[k];
                f2_Rp[k] = f2_B[k] - f2_Ra[k];
                f2_Ip[k] = (-f2_D[k]) - f2_Ia[k];
                fprintf(fp1,"%.9f ", f2_Ip[k]);
            }
            fprintf(fp1,"\n");
        }
        fprintf(fp1,"\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "splot '%s' using 1:2:3 w l t 'b2_{Amp}=0.00', \
        '%s' using 1:2:4 w l t 'b2_{Amp}=0.33', \
        '%s' using 1:2:5 w l t 'b2_{Amp}=0.66', \
        '%s' using 1:2:6 w l t 'b2_{Amp}=1.00'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set output 'ERR_DF2.svg'",
        "set key box width -3 Left top right",
        "set xlabel '{/Symbol W}'",
        "set ylabel 'b2_P'",
        "set zlabel 'f2_R'",
        "set xrange [0.0:25.0]",
        "set yrange [-4.0:4.0]",
        "set zrange [-0.01:0.01]",
        "set xyplane 0.1",
        "set hidden3d",
        "set linetype 1 lc rgb '#377EB8'",
        "set linetype 2 lc rgb '#A65628'",
        "set linetype 3 lc rgb '#E41A1C'",
        "set linetype 4 lc rgb '#00CED1'",
        "set linetype 5 lc rgb '#4DAF4A'",
        "set linetype 6 lc rgb '#984EA3'",
        "set linetype 7 lc rgb '#FF7F00'",
        "set linetype 8 lc rgb '#999999'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ANA_AP0
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double omega = 0.0, Acs = 1.0e-5, Ey = 3.2e9, rho = 1.17e3;
    double Zch = Acs*std::sqrt(Ey*rho);

    // typical m (0.001, 0.1)
    double m[LINE_P][CELL_NUM] = {
        {0.05, 0.05, 0.05, 0.05}, // Example 1: Default
        {0.05, 0.05, 0.05, 0.05}, // Example 2: Aperiodic mK
        {0.05, 0.05, 0.05, 0.05}, // Example 3: Aperiodic C
        {0.05, 0.05, 0.05, 0.05}, // Example 4: Aperiodic dx
        {0.05, 0.05, 0.05, 0.05}  // Example 5: Fully aperiodic
    };
    // typical K (0.004, 10k)
    double K[LINE_P][CELL_NUM] = {
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0}
    };
    // typical C (0.0, 0.4)
    double C[LINE_P][CELL_NUM] = {
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32}
    };
    // total L 4.9 (x_n-x_n+1)
    double x[LINE_P][CELL_NUM-1] = {
        {-1.0, -1.0, -1.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-2.0, -2.0, -2.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-3.0, -3.0, -3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-5.0, -5.0, -5.0}, // sum = 4.90 m, min = 0.13 m >= 0.1 m
        {-10.0, -10.0, -10.0}  // sum = 4.90 m, min = 0.33 m >= 0.1 m
    };

    for (int O = 0; O < (2 * RESOLUTION_P); ++O)
    {
        if (O < RESOLUTION_P)
        {omega = PLOT_MIN_omega+O*(PLOT_MID_omega-PLOT_MIN_omega)/RESOLUTION_P;}
        else
        {omega = PLOT_MID_omega+(O-RESOLUTION_P)*(PLOT_MAX_omega-PLOT_MID_omega)/RESOLUTION_P;}
        fprintf(fp1, "%.9lf ", omega);

        for (int L = 0; L < LINE_P; ++L)
        {
            std::complex<double> M[2*(CELL_NUM + 1)][2*(CELL_NUM + 1)] = {0.0};
            std::complex<double> E[2*(CELL_NUM + 1)] = {0.0};

            M[0][0] = std::complex<double>(1.0, 0.0);
            for (int b = 0; b < (CELL_NUM-1); ++b)
            {
                double Omega = omega*std::sqrt(m[L][b]/K[L][b]);
                double mu = std::sqrt(m[L][b]*K[L][b])/Zch;
                double zeta = 0.5*C[L][b]/std::sqrt(m[L][b]*K[L][b]);
                double eta = std::sqrt(K[L][b]*rho/(m[L][b]*Ey));

                std::complex<double> den = 1.0+0.5*IMAG_I*Omega*mu
                    *(1.0+2.0*IMAG_I*Omega*zeta)
                    /(1.0-Omega*Omega+2.0*IMAG_I*Omega*zeta);
                std::complex<double> t = 1.0/den;
                std::complex<double> r = t-1.0;
                std::complex<double> Tr = std::exp(-IMAG_I*Omega*eta*x[L][b]);

                M[2*b+1][2*b] = t;
                M[2*b+1][2*b+2] = -Tr;
                M[2*b+1][2*b+3] = r/Tr;
                M[2*b+2][2*b] = r;
                M[2*b+2][2*b+1] = std::complex<double>(-1.0, 0.0);
                M[2*b+2][2*b+3] = t/Tr;
            }

            double Omega = omega*std::sqrt(m[L][CELL_NUM-1]/K[L][CELL_NUM-1]);
            double mu = std::sqrt(m[L][CELL_NUM-1]*K[L][CELL_NUM-1])/Zch;
            double zeta = 0.5*C[L][CELL_NUM-1]/std::sqrt(m[L][CELL_NUM-1]*K[L][CELL_NUM-1]);

            std::complex<double> den = 1.0+0.5*IMAG_I*Omega*mu
                *(1.0+2.0*IMAG_I*Omega*zeta)
                /(1.0-Omega*Omega+2.0*IMAG_I*Omega*zeta);
            std::complex<double> t = 1.0/den;
            std::complex<double> r = t-1.0;

            M[2*CELL_NUM-1][2*CELL_NUM-2] = t;
            M[2*CELL_NUM-1][2*CELL_NUM] = std::complex<double>(-1.0, 0.0);
            M[2*CELL_NUM-1][2*CELL_NUM+1] = r;
            M[2*CELL_NUM][2*CELL_NUM-2] = r;
            M[2*CELL_NUM][2*CELL_NUM-1] = std::complex<double>(-1.0, 0.0);
            M[2*CELL_NUM][2*CELL_NUM+1] = t;
            M[2*CELL_NUM+1][2*CELL_NUM+1] = std::complex<double>(1.0, 0.0);

            E[0] = std::complex<double>(0.987, 0.123);

            // 直接调用重构后的 MATRIX_zgesv，无需强制类型转换！
            int info = MATRIX_zgesv(&M[0][0],E,2*(CELL_NUM+1));
            if (info)
            {printf("error when solving inv matrix!\ninfo: %d.\n", info);}

            std::complex<double> over_T = E[2*CELL_NUM]/E[0];
            fprintf(fp1, "%.9lf ", std::abs(over_T));
        }
        fprintf(fp1, "\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:2 w l ls 1 t '$Dx$=1.0m', \
        '%s' using 1:3 w l ls 2 t '$Dx$=2.0m', \
        '%s' using 1:4 w l ls 3 t '$Dx$=3.0m', \
        '%s' using 1:5 w l ls 4 t '$Dx$=5.0m', \
        '%s' using 1:6 w l ls 5 t '$Dx$=10.0m'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set zeroaxis",
        "set key opaque box width -2 Left bottom right",
        "set output 'ANA_AP0.svg'",
        "set xlabel 'Frequency $Omega$ (Hz)'",
        "set ylabel 'Transmission ratio'",
        "f(x) = (x <= 800) ? 0.0005*x : 0.4 + 0.000125*(x-800)",
        "f_inv(u) = (u <= 0.4) ? 2000.0*u : 800.0 + 8000.0*(u-0.4)",
        "set nonlinear x via f(x) inverse f_inv(x)",
        "set xrange [0.0:5600.0]",
        "set yrange [0.0:1.2]",
        "set xtics ('0' 0, '200' 200, '400' 400, '600' 600, '800' 800, \
        '2000' 2000, '3000' 3000, '4000' 4000, '5000' 5000) nomirror",
        "set ytics nomirror",
        "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
        "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
        "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
        "set style line 4 lt 1 lw 2 lc rgb '#2ECC71'",
        "set style line 5 lt 1 lw 2 lc rgb '#3498DB'",
        "set arrow from 800, graph 0 to 800, graph 1 \
        nohead dt 2 lw 1 lc rgb 'black'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NNA_AP0
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    FILE *fp_res = fopen(RES_FILE, "w");
    if (fp_res == NULL) { printf("error opening residual history file!\r\n"); }

    const int N_FREQ = 2*RESOLUTION_P; // 2000 个频率点
    const int N_SYS = N_FREQ * LINE_P;
    const int HALF_WIN = STAG_WINDOW / 2;
    const double EPS_NORM = 1.0e-15;

    double Acs = 1.0e-5, Ey = 3.2e9, rho = 1.17e3;
    double Zch = Acs * std::sqrt(Ey * rho);

    // typical m (0.001, 0.1)
    double m[LINE_P][CELL_NUM] = {
        {0.05, 0.05, 0.05, 0.05}, // Example 1: Default
        {0.05, 0.05, 0.05, 0.05}, // Example 2: Aperiodic mK
        {0.05, 0.05, 0.05, 0.05}, // Example 3: Aperiodic C
        {0.05, 0.05, 0.05, 0.05}, // Example 4: Aperiodic dx
        {0.05, 0.05, 0.05, 0.05}  // Example 5: Fully aperiodic
    };
    // typical K (0.004, 10k)
    double K[LINE_P][CELL_NUM] = {
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0}
    };
    // typical C (0.0, 0.4)
    double C[LINE_P][CELL_NUM] = {
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32}
    };
    // total L 4.9 (x_n-x_n+1)
    double x[LINE_P][CELL_NUM-1] = {
        {-1.0, -1.0, -1.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-2.0, -2.0, -2.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-3.0, -3.0, -3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-5.0, -5.0, -5.0}, // sum = 4.90 m, min = 0.13 m >= 0.1 m
        {-10.0, -10.0, -10.0}  // sum = 4.90 m, min = 0.33 m >= 0.1 m
    };

    // 1. 分配 Host 端全频率状态数组
    std::vector<double> omega_vec(N_FREQ);
    std::vector<double> Omega_all(BATCH), mu_all(BATCH), zeta_all(BATCH);
    std::vector<std::complex<double>> phase_shift(BATCH); // 预计算单元间相位传递因子 exp(i * k * x)

    std::vector<double> f1_R(BATCH, 0.0), f1_I(BATCH, 0.0);
    std::vector<double> b1_R(BATCH, 0.0), b1_I(BATCH, 0.0);
    std::vector<double> f2_R(BATCH, 0.0), f2_I(BATCH, 0.0);
    std::vector<double> b2_R(BATCH, 0.0), b2_I(BATCH, 0.0);
    std::vector<double> step_sq(BATCH, 0.0); // 缓存每个单元的步间更新平方和
    std::vector<char> inv(BATCH, 0);

    // Host 端输入/输出传输缓冲区
    std::vector<float> h_plot_x(BATCH * IPUT_DNSE_C);
    std::vector<float> h_plot_y(BATCH * DNSE_OPUT_C);

    // 2. 预计算所有频率点的无量纲参数、边界条件与相位传递因子
    for (int O = 0; O < N_FREQ; ++O)
    {
        if (O < RESOLUTION_P)
        {omega_vec[O] = PLOT_MIN_omega+O*(PLOT_MID_omega-PLOT_MIN_omega)/RESOLUTION_P;}
        else
        {omega_vec[O] = PLOT_MID_omega+(O-RESOLUTION_P)*(PLOT_MAX_omega-PLOT_MID_omega)/RESOLUTION_P;}

        for (int L = 0; L < LINE_P; ++L)
        {
            int base_idx = (O*LINE_P+L)*CELL_NUM;
            // 入射与透射边界条件
            f1_R[base_idx + 0] = 0.987;
            f1_I[base_idx + 0] = 0.123;
            b2_R[base_idx + CELL_NUM - 1] = 0.0;
            b2_I[base_idx + CELL_NUM - 1] = 0.0;

            for (int B = 0; B < CELL_NUM; ++B)
            {
                int idx = base_idx + B;
                double om = omega_vec[O]*std::sqrt(m[L][B]/K[L][B]);
                Omega_all[idx] = om;
                mu_all[idx] = std::sqrt(m[L][B]*K[L][B])/Zch;
                zeta_all[idx] = 0.5f*C[L][B]/std::sqrt(m[L][B]*K[L][B]);

                if (B < CELL_NUM - 1)
                {
                    double eta = std::sqrt(K[L][B]*rho/(m[L][B]*Ey));
                    double angle = om*eta*x[L][B];
                    phase_shift[idx] = std::complex<double>(std::cos(angle), std::sin(angle));
                }
            }
        }
    }
    // 配置需要记录残差历史曲线的代表性工况探针（可根据审稿人关注的频点自由增删）
    struct ResidualProbe
    {
        int L;               // 算例索引 (0:Default, 1:Aperiodic mK, 2:Aperiodic C, 3:Aperiodic mKCL)
        double target_omega; // 目标角频率 (rad/s)
        const char *tag;     // 列标题
        int O_idx;           // 自动匹配的最近频点索引
    };
    std::vector<ResidualProbe> probes =
    {
        {0, 316.2,  "Default_Resonance",  0}, // Example 1: 周期低阻尼局域共振中心
        {1, 329.60, "Aper_mK_LowDamp",    0}, // Example 2: 质量-刚度非周期低阻尼共振区
        {3, 350.0,  "Aper_dx_Spatial",    0}, // Example 4: 空间间距非周期缺陷模态区
        {4, 400.0,  "FullyAper_MultiScat",0}, // Example 5: 全参数非周期强多重散射区
        {4, 2000.0, "FullyAper_Passband", 0}  // Example 5: 高频通带快速收敛区
    };
    for (auto &p : probes)
    {
        double min_diff = 1.0e30;
        for (int O = 0; O < N_FREQ; ++O) {
            double diff = std::abs(omega_vec[O] - p.target_omega);
            if (diff < min_diff) {
                min_diff = diff;
                p.O_idx = O;
            }
        }
    }
    // 写入残差历史文件表头
    if (fp_res != NULL)
    {
        fprintf(fp_res, "# iter max_rel_Dx max_rel_Dr");
        for (const auto &p : probes) {
            fprintf(fp_res, " %s_Dx(w=%.1f) %s_Dr(w=%.1f)",
                    p.tag, omega_vec[p.O_idx], p.tag, omega_vec[p.O_idx]);
        }
        fprintf(fp_res, "\n");
    }

    // 3. GPU 全并行固定点迭代
    int final_iter = 0;
    double final_Dx = 0.0f, final_Dr = 0.0f;
    int worst_O_dx = 0, worst_L_dx = 0;
    int worst_O_dr = 0, worst_L_dr = 0;
    // 缓存当前步各系统的归一化残差，方便提取探针数据
    std::vector<double> sys_rel_dx(N_FREQ * LINE_P, 0.0);
    std::vector<double> sys_rel_dr(N_FREQ * LINE_P, 0.0);
    std::vector<float> sys_dx_ring((size_t)N_SYS * STAG_WINDOW, 0.0f);
    std::vector<char> sys_done(N_SYS, 0); // 0: 仍在迭代, 1: 严格收敛, 2: 平台收敛
    int active_count = N_SYS; // 尚未收敛的系统总数
    int strict_count = 0; // 触发严格收敛的系统数
    int plateau_count = 0; // 触发平台收敛的系统数

    for (int iter = 0; iter < ITER_MAX; ++iter)
    {
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 已收敛系统保持冻结，跳过重复的输入组装计算
            if (sys_done[idx/CELL_NUM]) {continue;}

            std::complex<double> f1(f1_R[idx], f1_I[idx]);
            std::complex<double> b2(b2_R[idx], b2_I[idx]);
            std::complex<double> ratio(0.0f, 0.0f);

            if (std::abs(f1) > std::abs(b2))
            {
                if (std::abs(f1) != 0.0f) {ratio = b2/f1;}
                inv[idx] = 0;
            }
            else
            {
                if (std::abs(b2) != 0.0f) {ratio = f1/b2;}
                inv[idx] = 1;
            }

            int offset = idx*IPUT_DNSE_C;
            h_plot_x[offset + 0] = (float)ratio.real();
            h_plot_x[offset + 1] = (float)(-ratio.imag());
            h_plot_x[offset + 2] = (float)NORM(Omega_all[idx], MIN_OMEGA, MAX_OMEGA);
            h_plot_x[offset + 3] = (float)NORM(mu_all[idx], MIN_MU, MAX_MU);
            h_plot_x[offset + 4] = (float)NORM(zeta_all[idx], MIN_ZETA, MAX_ZETA);
        }

        // H2D 拷贝 -> 8 层全并行前向传播 -> D2H 拷贝
        CHECK_CUDA(cudaMemcpy(d_x, h_plot_x.data(),
            BATCH*IPUT_DNSE_C*sizeof(float), cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
            BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
        EXEC_DNSE(2, 1); EXEC_TANH(2);
        EXEC_DNSE(3, 2); EXEC_TANH(3);
        EXEC_DNSE(4, 3); EXEC_TANH(4);
        EXEC_DNSE(5, 4); EXEC_TANH(5);
        EXEC_DNSE(6, 5); EXEC_TANH(6);
        EXEC_DNSE(7, 6); EXEC_TANH(7);
        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
            BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

        CHECK_CUDA(cudaMemcpy(h_plot_y.data(), d_z8,
            BATCH*DNSE_OPUT_C*sizeof(float), cudaMemcpyDeviceToHost));

        // 统一用当前轮次的 f1, b2 还原所有单元的出射波 b1, f2
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 冻结已收敛系统的出射波状态，防止等待慢点期间因近似噪声产生漂移
            if (sys_done[idx / CELL_NUM]) { continue; }

            int offset = idx * DNSE_OPUT_C;
            double ym_B = (double)h_plot_y[offset + 0];
            double ym_D = (double)h_plot_y[offset + 1];

            double b1_B = 0.0, b1_D = 0.0, f2_B = 0.0, f2_D = 0.0;
            int status = 0;
            if (!inv[idx]) {
                // 正向主导 (|f1| > |b2|)：左入射 f1，右入射 b2 -> 左出射 b1，右出射 f2
                status = analyticalRcovr(
                    (double)Omega_all[idx], (double)mu_all[idx], (double)zeta_all[idx],
                    (double)f1_R[idx], (double)(-f1_I[idx]),
                    (double)b2_R[idx], (double)(-b2_I[idx]),
                    ym_B, ym_D,
                    &b1_B, &b1_D, &f2_B, &f2_D
                );
            } else {
                // 反向主导 (|b2| >= |f1|)：镜像交换入射与出射指针，直接还原真实幅度
                status = analyticalRcovr(
                    (double)Omega_all[idx], (double)mu_all[idx], (double)zeta_all[idx],
                    (double)b2_R[idx], (double)(-b2_I[idx]),
                    (double)f1_R[idx], (double)(-f1_I[idx]),
                    ym_B, ym_D,
                    &f2_B, &f2_D, &b1_B, &b1_D
                );
            }
            if (status != 1)
            {printf("Error in analyticalRcovr at Plot (idx=%d)\r\n", idx);}

            // 还原为标准复数 (虚部 = -_D)
            double raw_b1_R = b1_B, raw_b1_I = (-b1_D);
            double raw_f2_R = f2_B, raw_f2_I = (-f2_D);

            double db_r = raw_b1_R - b1_R[idx], db_i = raw_b1_I - b1_I[idx];
            double df_r = raw_f2_R - f2_R[idx], df_i = raw_f2_I - f2_I[idx];
            step_sq[idx] = db_r*db_r + db_i*db_i + df_r*df_r + df_i*df_i;

            // 欠松弛更新: w_{J+1} = (1 - alpha) * w_J + alpha * G(w_J)
            b1_R[idx] = (1.0-RELAX_ALPHA)*b1_R[idx] + RELAX_ALPHA*raw_b1_R;
            b1_I[idx] = (1.0-RELAX_ALPHA)*b1_I[idx] + RELAX_ALPHA*raw_b1_I;
            f2_R[idx] = (1.0-RELAX_ALPHA)*f2_R[idx] + RELAX_ALPHA*raw_f2_R;
            f2_I[idx] = (1.0-RELAX_ALPHA)*f2_I[idx] + RELAX_ALPHA*raw_f2_I;
            //b1_R[idx] = new_b1_R; b1_I[idx] = new_b1_I;
            //f2_R[idx] = new_f2_R; f2_I[idx] = new_f2_I;
        }

        // 所有单元还原完毕后，再统一向相邻单元传递相位更新 f1, b2
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 跳过已冻结系统的相位传递更新
            if (sys_done[idx / CELL_NUM]) { continue; }

            int B = idx % CELL_NUM;
            if (B > 0)
            {
                std::complex<double> b1(b1_R[idx], b1_I[idx]);
                std::complex<double> mul = b1 * phase_shift[idx - 1];
                b2_R[idx - 1] = mul.real();
                b2_I[idx - 1] = mul.imag();
            }
            if (B < CELL_NUM-1)
            {
                std::complex<double> f2(f2_R[idx], f2_I[idx]);
                std::complex<double> mul = f2 * phase_shift[idx];
                f1_R[idx + 1] = mul.real();
                f1_I[idx + 1] = mul.imag();
            }
        }

        // 按独立系统 (O, L) 计算统一无量纲 L2 相对残差，并在单系统层面独立执行双层收敛判定
        double max_Dx = 0.0, max_Dr = 0.0;
        int ring_slot = iter % STAG_WINDOW;

        for (int O = 0; O < N_FREQ; ++O)
        {
            for (int L = 0; L < LINE_P; ++L)
            {
                int sys_id = O * LINE_P + L;
                double rel_dx = sys_rel_dx[sys_id];
                double rel_dr = sys_rel_dr[sys_id];

                // 仅对尚未收敛的系统重新计算残差并更新其专属滑动窗口
                if (!sys_done[sys_id])
                {
                    int base_idx = sys_id * CELL_NUM;

                    double dx_num_sq = 0.0; // 状态更新残差分子平方和（变化量平方和）
                    double state_den_sq = 0.0; // 当前出射波状态总能量 |b1|^2 + |f2|^2

                    double dr_num_sq = 0.0; // 位移连续性残差分子平方和 |(f1 + b1) - (f2 + b2)|^2
                    double field_den_sq = 0.0; // 界面四列波总能量 |f1|^2 + |b1|^2 + |f2|^2 + |b2|^2

                    for (int B = 0; B < CELL_NUM; ++B)
                    {
                        int idx = base_idx + B;

                        dx_num_sq += step_sq[idx];
                        double out_sq = b1_R[idx]*b1_R[idx] + b1_I[idx]*b1_I[idx]
                            + f2_R[idx]*f2_R[idx] + f2_I[idx]*f2_I[idx];
                        double in_sq = f1_R[idx]*f1_R[idx] + f1_I[idx]*f1_I[idx]
                            + b2_R[idx]*b2_R[idx] + b2_I[idx]*b2_I[idx];
                        state_den_sq += out_sq;
                        field_den_sq += (out_sq + in_sq);

                        double res_r = (f1_R[idx]+b1_R[idx]) - (f2_R[idx]+b2_R[idx]);
                        double res_i = (f1_I[idx]+b1_I[idx]) - (f2_I[idx]+b2_I[idx]);
                        dr_num_sq += res_r*res_r + res_i*res_i;
                    }

                    // 同时满足：入射幅值无关、振子数 N 无关、腔内场增强自适应、L2 波幅量纲
                    rel_dx = std::sqrt(dx_num_sq) / (std::sqrt(state_den_sq) + EPS_NORM);
                    rel_dr = std::sqrt(dr_num_sq) / (std::sqrt(field_den_sq) + EPS_NORM);

                    sys_rel_dx[sys_id] = rel_dx;
                    sys_rel_dr[sys_id] = rel_dr;

                    // 写入该系统专属的环形历史缓冲区
                    float *ring = &sys_dx_ring[(size_t)sys_id*STAG_WINDOW];
                    ring[ring_slot] = (float)rel_dx;

                    // Tier 1: 单系统严格收敛判定
                    if ((rel_dx < THR_DX) && (rel_dr < THR_DR))
                    {
                        sys_done[sys_id] = 1;
                        --active_count;
                        ++strict_count;
                    }
                    // Tier 2: 单系统滑动窗口平台收敛判定（消除跨工况高本底遮蔽与多数点稀释）
                    else if ((HALF_WIN > 0) && (iter + 1 >= STAG_WINDOW)
                        && (rel_dx < STAG_CAP_DX) && (rel_dr < STAG_CAP_DR))
                    {
                        double min_prev = 1.0e30, sum_prev = 0.0;
                        double min_curr = 1.0e30, sum_curr = 0.0;

                        for (int k = iter-2*HALF_WIN+1; k <= iter-HALF_WIN; ++k)
                        {
                            double v = (double)ring[k % STAG_WINDOW];
                            if (v < min_prev) {min_prev = v;}
                            sum_prev += v;
                        }
                        for (int k = iter-HALF_WIN+1; k <= iter; ++k)
                        {
                            double v = (double)ring[k % STAG_WINDOW];
                            if (v < min_curr) {min_curr = v;}
                            sum_curr += v;
                        }

                        double mean_prev = sum_prev / HALF_WIN;
                        double mean_curr = sum_curr / HALF_WIN;
                        // 后半窗口最小值不再创出新低，且均值降幅小于 5%，认定该系统已进入网络近似本底
                        if ((min_curr >= 0.98*min_prev)&&(mean_curr >= 0.95*mean_prev))
                        {
                            sys_done[sys_id] = 2;
                            --active_count;
                            ++plateau_count;
                        }
                    }
                }
                if (rel_dx > max_Dx) {max_Dx = rel_dx; worst_O_dx = O; worst_L_dx = L;}
                if (rel_dr > max_Dr) {max_Dr = rel_dr; worst_O_dr = O; worst_L_dr = L;}
            }
        }

        // 记录当前步的全局最坏残差及代表性频点残差历史
        if (fp_res != NULL) {
            fprintf(fp_res, "%d %.8e %.8e", iter + 1, max_Dx, max_Dr);
            for (const auto &p : probes) {
                int sid = p.O_idx * LINE_P + p.L;
                fprintf(fp_res, " %.8e %.8e", sys_rel_dx[sid], sys_rel_dr[sid]);
            }
            fprintf(fp_res, "\n");
        }

        final_iter = iter + 1;
        final_Dx = max_Dx;
        final_Dr = max_Dr;
        if (active_count == 0)
        {
            printf("Stop triggered: All %d systems converged (Strict: %d, Plateau: %d)\r\n",
                 N_SYS, strict_count, plateau_count);
            break;
        }
    }
    if (active_count > 0)
    {
        printf("Stop triggered by: ITER_MAX reached (Strict: %d, Plateau: %d, Unconverged: %d / %d)\r\n",
             strict_count, plateau_count, active_count, N_SYS);
    }

    if (fp_res != NULL)
    {fclose(fp_res); printf("residual file has been closed~\r\n");}

    printf("NNA_AP (alpha=%.2f) finished at iter=%d | max_rel_Dx=%.3e (L=%d, w=%.2f) | max_rel_Dr=%.3e (L=%d, w=%.2f)\r\n",
        RELAX_ALPHA, final_iter, final_Dx, worst_L_dx, omega_vec[worst_O_dx],
        final_Dr, worst_L_dr, omega_vec[worst_O_dr]);

    // 4. 按频率顺序写出数据文件
    for (int O = 0; O < N_FREQ; ++O) {
        fprintf(fp1, "%.9f ", omega_vec[O]);
        for (int L = 0; L < LINE_P; ++L) {
            int base_idx = (O*LINE_P+L)*CELL_NUM;
            std::complex<double> f1(f1_R[base_idx + 0], f1_I[base_idx + 0]);
            std::complex<double> f2(f2_R[base_idx + CELL_NUM - 1], f2_I[base_idx + CELL_NUM - 1]);
            std::complex<double> over_T = f2 / f1;
            fprintf(fp1, "%.9f ", std::abs(over_T));
        }
        fprintf(fp1, "\n");
    }

    if (fclose(fp1) == 0) {
        printf("plot file has been closed~\r\n");
    } else {
        printf("error closing Plot file!\r\n");
    }

    // 5. 调用 Gnuplot 绘图
    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:2 w l ls 1 t '$Dx$=1.0m', \
        '%s' using 1:3 w l ls 2 t '$Dx$=2.0m', \
        '%s' using 1:4 w l ls 3 t '$Dx$=3.0m', \
        '%s' using 1:5 w l ls 4 t '$Dx$=5.0m', \
        '%s' using 1:6 w l ls 5 t '$Dx$=10.0m'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set zeroaxis",
        "set key opaque box width -2 Left bottom right",
        "set output 'NNA_AP0.svg'",
        "set xlabel 'Angular frequency $omega$ (rad/s)'",
        "set ylabel 'Transmission ratio'",
        "f(x) = (x <= 800) ? 0.0005*x : 0.4 + 0.000125*(x-800)",
        "f_inv(u) = (u <= 0.4) ? 2000.0*u : 800.0 + 8000.0*(u-0.4)",
        "set nonlinear x via f(x) inverse f_inv(x)",
        "set xrange [0.0:5600.0]",
        "set yrange [0.0:1.2]",
        "set xtics ('0' 0, '200' 200, '400' 400, '600' 600, '800' 800, \
        '2000' 2000, '3000' 3000, '4000' 4000, '5000' 5000) nomirror",
        "set ytics nomirror",
        "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
        "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
        "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
        "set style line 4 lt 1 lw 2 lc rgb '#2ECC71'",
        "set style line 5 lt 1 lw 2 lc rgb '#3498DB'",
        "set arrow from 800, graph 0 to 800, graph 1 \
        nohead dt 2 lw 1 lc rgb 'black'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_ANA_AP1
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    double omega = 0.0, Acs = 1.0e-5, Ey = 3.2e9, rho = 1.17e3;
    double Zch = Acs*std::sqrt(Ey*rho);

    // typical m (0.001, 0.1)
    double m[LINE_P][CELL_NUM] = {
        {0.05, 0.05, 0.05, 0.05}, // Example 1: Default
        {0.10, 0.02, 0.04, 0.06}, // Example 2: Aperiodic mK
        {0.05, 0.05, 0.05, 0.05}, // Example 3: Aperiodic C
        {0.05, 0.05, 0.05, 0.05}, // Example 4: Aperiodic dx
        {0.01, 0.07, 0.04, 0.03}  // Example 5: Fully aperiodic
    };
    // typical K (0.004, 10k)
    double K[LINE_P][CELL_NUM] = {
        {5000.0, 5000.0, 5000.0, 5000.0},
        {8000.0, 5000.0, 6000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {6000.0, 9000.0, 5000.0, 7000.0}
    };
    // typical C (0.0, 0.4)
    double C[LINE_P][CELL_NUM] = {
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.09, 0.30, 0.10, 0.20},
        {0.32, 0.32, 0.32, 0.32},
        {0.06, 0.09, 0.40, 0.40}
    };
    // total L 4.9 (x_n-x_n+1)
    double x[LINE_P][CELL_NUM-1] = {
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-1.98, -2.79, -0.13},      // sum = 4.90 m, min = 0.13 m >= 0.1 m
        {-0.33, -0.35, -4.22}       // sum = 4.90 m, min = 0.33 m >= 0.1 m
    };

    for (int O = 0; O < (2 * RESOLUTION_P); ++O)
    {
        if (O < RESOLUTION_P)
        {omega = PLOT_MIN_omega+O*(PLOT_MID_omega-PLOT_MIN_omega)/RESOLUTION_P;}
        else
        {omega = PLOT_MID_omega+(O-RESOLUTION_P)*(PLOT_MAX_omega-PLOT_MID_omega)/RESOLUTION_P;}
        fprintf(fp1, "%.9lf ", omega);

        for (int L = 0; L < LINE_P; ++L)
        {
            std::complex<double> M[2*(CELL_NUM + 1)][2*(CELL_NUM + 1)] = {0.0};
            std::complex<double> E[2*(CELL_NUM + 1)] = {0.0};

            M[0][0] = std::complex<double>(1.0, 0.0);
            for (int b = 0; b < (CELL_NUM-1); ++b)
            {
                double Omega = omega*std::sqrt(m[L][b]/K[L][b]);
                double mu = std::sqrt(m[L][b]*K[L][b])/Zch;
                double zeta = 0.5*C[L][b]/std::sqrt(m[L][b]*K[L][b]);
                double eta = std::sqrt(K[L][b]*rho/(m[L][b]*Ey));

                std::complex<double> den = 1.0+0.5*IMAG_I*Omega*mu
                    *(1.0+2.0*IMAG_I*Omega*zeta)
                    /(1.0-Omega*Omega+2.0*IMAG_I*Omega*zeta);
                std::complex<double> t = 1.0/den;
                std::complex<double> r = t-1.0;
                std::complex<double> Tr = std::exp(-IMAG_I*Omega*eta*x[L][b]);

                M[2*b+1][2*b] = t;
                M[2*b+1][2*b+2] = -Tr;
                M[2*b+1][2*b+3] = r/Tr;
                M[2*b+2][2*b] = r;
                M[2*b+2][2*b+1] = std::complex<double>(-1.0, 0.0);
                M[2*b+2][2*b+3] = t/Tr;
            }

            double Omega = omega*std::sqrt(m[L][CELL_NUM-1]/K[L][CELL_NUM-1]);
            double mu = std::sqrt(m[L][CELL_NUM-1]*K[L][CELL_NUM-1])/Zch;
            double zeta = 0.5*C[L][CELL_NUM-1]/std::sqrt(m[L][CELL_NUM-1]*K[L][CELL_NUM-1]);

            std::complex<double> den = 1.0+0.5*IMAG_I*Omega*mu
                *(1.0+2.0*IMAG_I*Omega*zeta)
                /(1.0-Omega*Omega+2.0*IMAG_I*Omega*zeta);
            std::complex<double> t = 1.0/den;
            std::complex<double> r = t-1.0;

            M[2*CELL_NUM-1][2*CELL_NUM-2] = t;
            M[2*CELL_NUM-1][2*CELL_NUM] = std::complex<double>(-1.0, 0.0);
            M[2*CELL_NUM-1][2*CELL_NUM+1] = r;
            M[2*CELL_NUM][2*CELL_NUM-2] = r;
            M[2*CELL_NUM][2*CELL_NUM-1] = std::complex<double>(-1.0, 0.0);
            M[2*CELL_NUM][2*CELL_NUM+1] = t;
            M[2*CELL_NUM+1][2*CELL_NUM+1] = std::complex<double>(1.0, 0.0);

            E[0] = std::complex<double>(0.987, 0.123);

            // 直接调用重构后的 MATRIX_zgesv，无需强制类型转换！
            int info = MATRIX_zgesv(&M[0][0],E,2*(CELL_NUM+1));
            if (info)
            {printf("error when solving inv matrix!\ninfo: %d.\n", info);}

            std::complex<double> over_T = E[2*CELL_NUM]/E[0];
            fprintf(fp1, "%.9lf ", std::abs(over_T));
        }
        fprintf(fp1, "\n");
    }
    int PlotFileClose;
    PlotFileClose = fclose(fp1);
    if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
    else{printf("error closing Plot file!\r\n");}

    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:2 w l ls 1 t 'Default', \
        '%s' using 1:3 w l ls 2 t 'Aperiodic mK', \
        '%s' using 1:4 w l ls 3 t 'Aperiodic C', \
        '%s' using 1:5 w l ls 4 t 'Aperiodic dx', \
        '%s' using 1:6 w l ls 5 t 'Fully aperiodic'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set zeroaxis",
        "set key opaque box width -2 Left bottom right",
        "set output 'ANA_AP1.svg'",
        "set xlabel 'Angular frequency $omega$ (rad/s)'",
        "set ylabel 'Transmission ratio'",
        "f(x) = (x <= 800) ? 0.0005*x : 0.4 + 0.000125*(x-800)",
        "f_inv(u) = (u <= 0.4) ? 2000.0*u : 800.0 + 8000.0*(u-0.4)",
        "set nonlinear x via f(x) inverse f_inv(x)",
        "set xrange [0.0:5600.0]",
        "set yrange [0.0:1.2]",
        "set xtics ('0' 0, '200' 200, '400' 400, '600' 600, '800' 800, \
        '2000' 2000, '3000' 3000, '4000' 4000, '5000' 5000) nomirror",
        "set ytics nomirror",
        "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
        "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
        "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
        "set style line 4 lt 1 lw 2 lc rgb '#2ECC71'",
        "set style line 5 lt 1 lw 2 lc rgb '#3498DB'",
        "set arrow from 800, graph 0 to 800, graph 1 \
        nohead dt 2 lw 1 lc rgb 'black'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

#ifdef PLOT_NNA_AP
    // 绘制当前模型图像
    FILE *fp1 = NULL;
    const char *PlotFile = PLOT_FILE;
    fp1 = fopen(PlotFile, "wb");
    if(fp1 == NULL){printf("error opening plot file!\r\n");}

    FILE *fp_res = fopen(RES_FILE, "w");
    if (fp_res == NULL) { printf("error opening residual history file!\r\n"); }

    const int N_FREQ = 2*RESOLUTION_P; // 2000 个频率点
    const int N_SYS = N_FREQ * LINE_P;
    const int HALF_WIN = STAG_WINDOW / 2;
    const double EPS_NORM = 1.0e-15;

    double Acs = 1.0e-5, Ey = 3.2e9, rho = 1.17e3;
    double Zch = Acs * std::sqrt(Ey * rho);

    // typical m (0.001, 0.1)
    double m[LINE_P][CELL_NUM] = {
        {0.05, 0.05, 0.05, 0.05}, // Example 1: Default
        {0.10, 0.02, 0.04, 0.06}, // Example 2: Aperiodic mK
        {0.05, 0.05, 0.05, 0.05}, // Example 3: Aperiodic C
        {0.05, 0.05, 0.05, 0.05}, // Example 4: Aperiodic dx
        {0.01, 0.07, 0.04, 0.03}  // Example 5: Fully aperiodic
    };
    // typical K (0.004, 10k)
    double K[LINE_P][CELL_NUM] = {
        {5000.0, 5000.0, 5000.0, 5000.0},
        {8000.0, 5000.0, 6000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {5000.0, 5000.0, 5000.0, 5000.0},
        {6000.0, 9000.0, 5000.0, 7000.0}
    };
    // typical C (0.0, 0.4)
    double C[LINE_P][CELL_NUM] = {
        {0.32, 0.32, 0.32, 0.32},
        {0.32, 0.32, 0.32, 0.32},
        {0.09, 0.30, 0.10, 0.20},
        {0.32, 0.32, 0.32, 0.32},
        {0.06, 0.09, 0.40, 0.40}
    };
    // total L 4.9 (x_n-x_n+1)
    double x[LINE_P][CELL_NUM-1] = {
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-4.9 / 3.0, -4.9 / 3.0, -4.9 / 3.0}, // sum = 4.90 m, each = 1.6333 m >= 0.1 m
        {-1.98, -2.79, -0.13},      // sum = 4.90 m, min = 0.13 m >= 0.1 m
        {-0.33, -0.35, -4.22}       // sum = 4.90 m, min = 0.33 m >= 0.1 m
    };

    // 1. 分配 Host 端全频率状态数组
    std::vector<double> omega_vec(N_FREQ);
    std::vector<double> Omega_all(BATCH), mu_all(BATCH), zeta_all(BATCH);
    std::vector<std::complex<double>> phase_shift(BATCH); // 预计算单元间相位传递因子 exp(i * k * x)

    std::vector<double> f1_R(BATCH, 0.0), f1_I(BATCH, 0.0);
    std::vector<double> b1_R(BATCH, 0.0), b1_I(BATCH, 0.0);
    std::vector<double> f2_R(BATCH, 0.0), f2_I(BATCH, 0.0);
    std::vector<double> b2_R(BATCH, 0.0), b2_I(BATCH, 0.0);
    std::vector<double> step_sq(BATCH, 0.0); // 缓存每个单元的步间更新平方和
    std::vector<char> inv(BATCH, 0);

    // Host 端输入/输出传输缓冲区
    std::vector<float> h_plot_x(BATCH * IPUT_DNSE_C);
    std::vector<float> h_plot_y(BATCH * DNSE_OPUT_C);

    // 2. 预计算所有频率点的无量纲参数、边界条件与相位传递因子
    for (int O = 0; O < N_FREQ; ++O)
    {
        if (O < RESOLUTION_P)
        {omega_vec[O] = PLOT_MIN_omega+O*(PLOT_MID_omega-PLOT_MIN_omega)/RESOLUTION_P;}
        else
        {omega_vec[O] = PLOT_MID_omega+(O-RESOLUTION_P)*(PLOT_MAX_omega-PLOT_MID_omega)/RESOLUTION_P;}

        for (int L = 0; L < LINE_P; ++L)
        {
            int base_idx = (O*LINE_P+L)*CELL_NUM;
            // 入射与透射边界条件
            f1_R[base_idx + 0] = 0.987;
            f1_I[base_idx + 0] = 0.123;
            b2_R[base_idx + CELL_NUM - 1] = 0.0;
            b2_I[base_idx + CELL_NUM - 1] = 0.0;

            for (int B = 0; B < CELL_NUM; ++B)
            {
                int idx = base_idx + B;
                double om = omega_vec[O]*std::sqrt(m[L][B]/K[L][B]);
                Omega_all[idx] = om;
                mu_all[idx] = std::sqrt(m[L][B]*K[L][B])/Zch;
                zeta_all[idx] = 0.5f*C[L][B]/std::sqrt(m[L][B]*K[L][B]);

                if (B < CELL_NUM - 1)
                {
                    double eta = std::sqrt(K[L][B]*rho/(m[L][B]*Ey));
                    double angle = om*eta*x[L][B];
                    phase_shift[idx] = std::complex<double>(std::cos(angle), std::sin(angle));
                }
            }
        }
    }
    // 配置需要记录残差历史曲线的代表性工况探针（可根据审稿人关注的频点自由增删）
    struct ResidualProbe
    {
        int L;               // 算例索引 (0:Default, 1:Aperiodic mK, 2:Aperiodic C, 3:Aperiodic mKCL)
        double target_omega; // 目标角频率 (rad/s)
        const char *tag;     // 列标题
        int O_idx;           // 自动匹配的最近频点索引
    };
    std::vector<ResidualProbe> probes =
    {
        {0, 316.2,  "Default_Resonance",  0}, // Example 1: 周期低阻尼局域共振中心
        {1, 329.60, "Aper_mK_LowDamp",    0}, // Example 2: 质量-刚度非周期低阻尼共振区
        {3, 350.0,  "Aper_dx_Spatial",    0}, // Example 4: 空间间距非周期缺陷模态区
        {4, 400.0,  "FullyAper_MultiScat",0}, // Example 5: 全参数非周期强多重散射区
        {4, 2000.0, "FullyAper_Passband", 0}  // Example 5: 高频通带快速收敛区
    };
    for (auto &p : probes)
    {
        double min_diff = 1.0e30;
        for (int O = 0; O < N_FREQ; ++O) {
            double diff = std::abs(omega_vec[O] - p.target_omega);
            if (diff < min_diff) {
                min_diff = diff;
                p.O_idx = O;
            }
        }
    }
    // 写入残差历史文件表头
    if (fp_res != NULL)
    {
        fprintf(fp_res, "# iter max_rel_Dx max_rel_Dr");
        for (const auto &p : probes) {
            fprintf(fp_res, " %s_Dx(w=%.1f) %s_Dr(w=%.1f)",
                    p.tag, omega_vec[p.O_idx], p.tag, omega_vec[p.O_idx]);
        }
        fprintf(fp_res, "\n");
    }

    // 3. GPU 全并行固定点迭代
    int final_iter = 0;
    double final_Dx = 0.0f, final_Dr = 0.0f;
    int worst_O_dx = 0, worst_L_dx = 0;
    int worst_O_dr = 0, worst_L_dr = 0;
    // 缓存当前步各系统的归一化残差，方便提取探针数据
    std::vector<double> sys_rel_dx(N_FREQ * LINE_P, 0.0);
    std::vector<double> sys_rel_dr(N_FREQ * LINE_P, 0.0);
    std::vector<float> sys_dx_ring((size_t)N_SYS * STAG_WINDOW, 0.0f);
    std::vector<char> sys_done(N_SYS, 0); // 0: 仍在迭代, 1: 严格收敛, 2: 平台收敛
    int active_count = N_SYS; // 尚未收敛的系统总数
    int strict_count = 0; // 触发严格收敛的系统数
    int plateau_count = 0; // 触发平台收敛的系统数

    for (int iter = 0; iter < ITER_MAX; ++iter)
    {
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 已收敛系统保持冻结，跳过重复的输入组装计算
            if (sys_done[idx/CELL_NUM]) {continue;}

            std::complex<double> f1(f1_R[idx], f1_I[idx]);
            std::complex<double> b2(b2_R[idx], b2_I[idx]);
            std::complex<double> ratio(0.0f, 0.0f);

            if (std::abs(f1) > std::abs(b2))
            {
                if (std::abs(f1) != 0.0f) {ratio = b2/f1;}
                inv[idx] = 0;
            }
            else
            {
                if (std::abs(b2) != 0.0f) {ratio = f1/b2;}
                inv[idx] = 1;
            }

            int offset = idx*IPUT_DNSE_C;
            h_plot_x[offset + 0] = (float)ratio.real();
            h_plot_x[offset + 1] = (float)(-ratio.imag());
            h_plot_x[offset + 2] = (float)NORM(Omega_all[idx], MIN_OMEGA, MAX_OMEGA);
            h_plot_x[offset + 3] = (float)NORM(mu_all[idx], MIN_MU, MAX_MU);
            h_plot_x[offset + 4] = (float)NORM(zeta_all[idx], MIN_ZETA, MAX_ZETA);
        }

        // H2D 拷贝 -> 8 层全并行前向传播 -> D2H 拷贝
        CHECK_CUDA(cudaMemcpy(d_x, h_plot_x.data(),
            BATCH*IPUT_DNSE_C*sizeof(float), cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
            BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
        EXEC_DNSE(2, 1); EXEC_TANH(2);
        EXEC_DNSE(3, 2); EXEC_TANH(3);
        EXEC_DNSE(4, 3); EXEC_TANH(4);
        EXEC_DNSE(5, 4); EXEC_TANH(5);
        EXEC_DNSE(6, 5); EXEC_TANH(6);
        EXEC_DNSE(7, 6); EXEC_TANH(7);
        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
            BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

        CHECK_CUDA(cudaMemcpy(h_plot_y.data(), d_z8,
            BATCH*DNSE_OPUT_C*sizeof(float), cudaMemcpyDeviceToHost));

        // 统一用当前轮次的 f1, b2 还原所有单元的出射波 b1, f2
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 冻结已收敛系统的出射波状态，防止等待慢点期间因近似噪声产生漂移
            if (sys_done[idx / CELL_NUM]) { continue; }

            int offset = idx * DNSE_OPUT_C;
            double ym_B = (double)h_plot_y[offset + 0];
            double ym_D = (double)h_plot_y[offset + 1];

            double b1_B = 0.0, b1_D = 0.0, f2_B = 0.0, f2_D = 0.0;
            int status = 0;
            if (!inv[idx]) {
                // 正向主导 (|f1| > |b2|)：左入射 f1，右入射 b2 -> 左出射 b1，右出射 f2
                status = analyticalRcovr(
                    (double)Omega_all[idx], (double)mu_all[idx], (double)zeta_all[idx],
                    (double)f1_R[idx], (double)(-f1_I[idx]),
                    (double)b2_R[idx], (double)(-b2_I[idx]),
                    ym_B, ym_D,
                    &b1_B, &b1_D, &f2_B, &f2_D
                );
            } else {
                // 反向主导 (|b2| >= |f1|)：镜像交换入射与出射指针，直接还原真实幅度
                status = analyticalRcovr(
                    (double)Omega_all[idx], (double)mu_all[idx], (double)zeta_all[idx],
                    (double)b2_R[idx], (double)(-b2_I[idx]),
                    (double)f1_R[idx], (double)(-f1_I[idx]),
                    ym_B, ym_D,
                    &f2_B, &f2_D, &b1_B, &b1_D
                );
            }
            if (status != 1)
            {printf("Error in analyticalRcovr at Plot (idx=%d)\r\n", idx);}

            // 还原为标准复数 (虚部 = -_D)
            double raw_b1_R = b1_B, raw_b1_I = (-b1_D);
            double raw_f2_R = f2_B, raw_f2_I = (-f2_D);

            double db_r = raw_b1_R - b1_R[idx], db_i = raw_b1_I - b1_I[idx];
            double df_r = raw_f2_R - f2_R[idx], df_i = raw_f2_I - f2_I[idx];
            step_sq[idx] = db_r*db_r + db_i*db_i + df_r*df_r + df_i*df_i;

            // 欠松弛更新: w_{J+1} = (1 - alpha) * w_J + alpha * G(w_J)
            b1_R[idx] = (1.0-RELAX_ALPHA)*b1_R[idx] + RELAX_ALPHA*raw_b1_R;
            b1_I[idx] = (1.0-RELAX_ALPHA)*b1_I[idx] + RELAX_ALPHA*raw_b1_I;
            f2_R[idx] = (1.0-RELAX_ALPHA)*f2_R[idx] + RELAX_ALPHA*raw_f2_R;
            f2_I[idx] = (1.0-RELAX_ALPHA)*f2_I[idx] + RELAX_ALPHA*raw_f2_I;
            //b1_R[idx] = new_b1_R; b1_I[idx] = new_b1_I;
            //f2_R[idx] = new_f2_R; f2_I[idx] = new_f2_I;
        }

        // 所有单元还原完毕后，再统一向相邻单元传递相位更新 f1, b2
        for (int idx = 0; idx < BATCH; ++idx)
        {
            // 跳过已冻结系统的相位传递更新
            if (sys_done[idx / CELL_NUM]) { continue; }

            int B = idx % CELL_NUM;
            if (B > 0)
            {
                std::complex<double> b1(b1_R[idx], b1_I[idx]);
                std::complex<double> mul = b1 * phase_shift[idx - 1];
                b2_R[idx - 1] = mul.real();
                b2_I[idx - 1] = mul.imag();
            }
            if (B < CELL_NUM-1)
            {
                std::complex<double> f2(f2_R[idx], f2_I[idx]);
                std::complex<double> mul = f2 * phase_shift[idx];
                f1_R[idx + 1] = mul.real();
                f1_I[idx + 1] = mul.imag();
            }
        }

        // 按独立系统 (O, L) 计算统一无量纲 L2 相对残差，并在单系统层面独立执行双层收敛判定
        double max_Dx = 0.0, max_Dr = 0.0;
        int ring_slot = iter % STAG_WINDOW;

        for (int O = 0; O < N_FREQ; ++O)
        {
            for (int L = 0; L < LINE_P; ++L)
            {
                int sys_id = O * LINE_P + L;
                double rel_dx = sys_rel_dx[sys_id];
                double rel_dr = sys_rel_dr[sys_id];

                // 仅对尚未收敛的系统重新计算残差并更新其专属滑动窗口
                if (!sys_done[sys_id])
                {
                    int base_idx = sys_id * CELL_NUM;

                    double dx_num_sq = 0.0; // 状态更新残差分子平方和（变化量平方和）
                    double state_den_sq = 0.0; // 当前出射波状态总能量 |b1|^2 + |f2|^2

                    double dr_num_sq = 0.0; // 位移连续性残差分子平方和 |(f1 + b1) - (f2 + b2)|^2
                    double field_den_sq = 0.0; // 界面四列波总能量 |f1|^2 + |b1|^2 + |f2|^2 + |b2|^2

                    for (int B = 0; B < CELL_NUM; ++B)
                    {
                        int idx = base_idx + B;

                        dx_num_sq += step_sq[idx];
                        double out_sq = b1_R[idx]*b1_R[idx] + b1_I[idx]*b1_I[idx]
                            + f2_R[idx]*f2_R[idx] + f2_I[idx]*f2_I[idx];
                        double in_sq = f1_R[idx]*f1_R[idx] + f1_I[idx]*f1_I[idx]
                            + b2_R[idx]*b2_R[idx] + b2_I[idx]*b2_I[idx];
                        state_den_sq += out_sq;
                        field_den_sq += (out_sq + in_sq);

                        double res_r = (f1_R[idx]+b1_R[idx]) - (f2_R[idx]+b2_R[idx]);
                        double res_i = (f1_I[idx]+b1_I[idx]) - (f2_I[idx]+b2_I[idx]);
                        dr_num_sq += res_r*res_r + res_i*res_i;
                    }

                    // 同时满足：入射幅值无关、振子数 N 无关、腔内场增强自适应、L2 波幅量纲
                    rel_dx = std::sqrt(dx_num_sq) / (std::sqrt(state_den_sq) + EPS_NORM);
                    rel_dr = std::sqrt(dr_num_sq) / (std::sqrt(field_den_sq) + EPS_NORM);

                    sys_rel_dx[sys_id] = rel_dx;
                    sys_rel_dr[sys_id] = rel_dr;

                    // 写入该系统专属的环形历史缓冲区
                    float *ring = &sys_dx_ring[(size_t)sys_id*STAG_WINDOW];
                    ring[ring_slot] = (float)rel_dx;

                    // Tier 1: 单系统严格收敛判定
                    if ((rel_dx < THR_DX) && (rel_dr < THR_DR))
                    {
                        sys_done[sys_id] = 1;
                        --active_count;
                        ++strict_count;
                    }
                    // Tier 2: 单系统滑动窗口平台收敛判定（消除跨工况高本底遮蔽与多数点稀释）
                    else if ((HALF_WIN > 0) && (iter + 1 >= STAG_WINDOW)
                        && (rel_dx < STAG_CAP_DX) && (rel_dr < STAG_CAP_DR))
                    {
                        double min_prev = 1.0e30, sum_prev = 0.0;
                        double min_curr = 1.0e30, sum_curr = 0.0;

                        for (int k = iter-2*HALF_WIN+1; k <= iter-HALF_WIN; ++k)
                        {
                            double v = (double)ring[k % STAG_WINDOW];
                            if (v < min_prev) {min_prev = v;}
                            sum_prev += v;
                        }
                        for (int k = iter-HALF_WIN+1; k <= iter; ++k)
                        {
                            double v = (double)ring[k % STAG_WINDOW];
                            if (v < min_curr) {min_curr = v;}
                            sum_curr += v;
                        }

                        double mean_prev = sum_prev / HALF_WIN;
                        double mean_curr = sum_curr / HALF_WIN;
                        // 后半窗口最小值不再创出新低，且均值降幅小于 5%，认定该系统已进入网络近似本底
                        if ((min_curr >= 0.98*min_prev)&&(mean_curr >= 0.95*mean_prev))
                        {
                            sys_done[sys_id] = 2;
                            --active_count;
                            ++plateau_count;
                        }
                    }
                }
                if (rel_dx > max_Dx) {max_Dx = rel_dx; worst_O_dx = O; worst_L_dx = L;}
                if (rel_dr > max_Dr) {max_Dr = rel_dr; worst_O_dr = O; worst_L_dr = L;}
            }
        }

        // 记录当前步的全局最坏残差及代表性频点残差历史
        if (fp_res != NULL) {
            fprintf(fp_res, "%d %.8e %.8e", iter + 1, max_Dx, max_Dr);
            for (const auto &p : probes) {
                int sid = p.O_idx * LINE_P + p.L;
                fprintf(fp_res, " %.8e %.8e", sys_rel_dx[sid], sys_rel_dr[sid]);
            }
            fprintf(fp_res, "\n");
        }

        final_iter = iter + 1;
        final_Dx = max_Dx;
        final_Dr = max_Dr;
        if (active_count == 0)
        {
            printf("Stop triggered: All %d systems converged (Strict: %d, Plateau: %d)\r\n",
                 N_SYS, strict_count, plateau_count);
            break;
        }
    }
    if (active_count > 0)
    {
        printf("Stop triggered by: ITER_MAX reached (Strict: %d, Plateau: %d, Unconverged: %d / %d)\r\n",
             strict_count, plateau_count, active_count, N_SYS);
    }

    if (fp_res != NULL)
    {fclose(fp_res); printf("residual file has been closed~\r\n");}

    printf("NNA_AP (alpha=%.2f) finished at iter=%d | max_rel_Dx=%.3e (L=%d, w=%.2f) | max_rel_Dr=%.3e (L=%d, w=%.2f)\r\n",
        RELAX_ALPHA, final_iter, final_Dx, worst_L_dx, omega_vec[worst_O_dx],
        final_Dr, worst_L_dr, omega_vec[worst_O_dr]);

    // 4. 按频率顺序写出数据文件
    for (int O = 0; O < N_FREQ; ++O) {
        fprintf(fp1, "%.9f ", omega_vec[O]);
        for (int L = 0; L < LINE_P; ++L) {
            int base_idx = (O*LINE_P+L)*CELL_NUM;
            std::complex<double> f1(f1_R[base_idx + 0], f1_I[base_idx + 0]);
            std::complex<double> f2(f2_R[base_idx + CELL_NUM - 1], f2_I[base_idx + CELL_NUM - 1]);
            std::complex<double> over_T = f2 / f1;
            fprintf(fp1, "%.9f ", std::abs(over_T));
        }
        fprintf(fp1, "\n");
    }

    if (fclose(fp1) == 0) {
        printf("plot file has been closed~\r\n");
    } else {
        printf("error closing Plot file!\r\n");
    }

    // 5. 调用 Gnuplot 绘图
    #define COMMANDSNUM 21
    char commandInput[1024];
    snprintf(commandInput, sizeof(commandInput),
        "plot '%s' using 1:2 w l ls 1 t 'Default', \
        '%s' using 1:3 w l ls 2 t 'Aperiodic mK', \
        '%s' using 1:4 w l ls 3 t 'Aperiodic C', \
        '%s' using 1:5 w l ls 4 t 'Aperiodic dx', \
        '%s' using 1:6 w l ls 5 t 'Fully aperiodic'",
        PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
    const char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
        "set zeroaxis",
        "set key opaque box width -2 Left bottom right",
        "set output 'NNA_AP1.svg'",
        "set xlabel 'Angular frequency $omega$ (rad/s)'",
        "set ylabel 'Transmission ratio'",
        "f(x) = (x <= 800) ? 0.0005*x : 0.4 + 0.000125*(x-800)",
        "f_inv(u) = (u <= 0.4) ? 2000.0*u : 800.0 + 8000.0*(u-0.4)",
        "set nonlinear x via f(x) inverse f_inv(x)",
        "set xrange [0.0:5600.0]",
        "set yrange [0.0:1.2]",
        "set xtics ('0' 0, '200' 200, '400' 400, '600' 600, '800' 800, \
        '2000' 2000, '3000' 3000, '4000' 4000, '5000' 5000) nomirror",
        "set ytics nomirror",
        "set style line 1 lt 1 lw 2 lc rgb '#2C3E50'",
        "set style line 2 lt 1 lw 2 lc rgb '#E74C3C'",
        "set style line 3 lt 1 lw 2 lc rgb '#F1C40F'",
        "set style line 4 lt 1 lw 2 lc rgb '#2ECC71'",
        "set style line 5 lt 1 lw 2 lc rgb '#3498DB'",
        "set arrow from 800, graph 0 to 800, graph 1 \
        nohead dt 2 lw 1 lc rgb 'black'",
        commandInput,
        "exit"};
    FILE *gnupipe = NULL;
    gnupipe = popen("gnuplot -persist", "w");// "w"为打开一个可供写入的新文件
                                             // 如果这个文件已经存在，则其内容
                                             // 会被删除
    for(int n = 0; n < COMMANDSNUM; n ++)// n句指令就循环n次
    {
        fprintf(gnupipe, "%s\n", GnuCommands[n]);
    }
    int gnupipeClose;
    gnupipeClose = pclose(gnupipe);
    if(gnupipeClose == 0){}//printf("Gnupipe has been closed~\r\n");}
    else{printf("error closing Gnupipe!\r\n");}
#endif

    int OputFileClose;
    OputFileClose = fclose(fp);
    if(OputFileClose == 0){printf("output file has been closed~\r\n");}
    else{printf("error closing output file!\r\n");}

/*--------------------解除神经网络模型---------------------------------------*/
#define FREE_MEM(name) \
cudaFree(d_w##name);cudaFree(d_b##name);cudaFree(d_z##name); \
cudaFree(d_h##name); \
cudaFree(d_Mw##name);cudaFree(d_Mb##name);cudaFree(d_Vw##name); \
cudaFree(d_Vb##name)

    cudnnDestroy(cudnnHandle);
    cublasDestroy(cublasHandle);
    cudaFree(d_x);
    FREE_MEM(1);FREE_MEM(2);FREE_MEM(3);FREE_MEM(4);FREE_MEM(5);
    FREE_MEM(6);FREE_MEM(7);
    cudaFree(d_w8);cudaFree(d_b8);
    cudaFree(d_z8);
    cudaFree(d_Mw8);cudaFree(d_Mb8);cudaFree(d_Vw8);cudaFree(d_Vb8);
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/




