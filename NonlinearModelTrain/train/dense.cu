/* header -------------------------------------------------------------------*/
/**
  * 文件名称：dense.c
  * 日    期：2025/02/05
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "dense.h"
#include "analytical.h"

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
/* cuDNNhandle */
__global__ void scaleUniformKernel(float *data, int n, float a, float b);
curandStatus_t curandGenerateUniformRange(curandGenerator_t cuGen,
        float *output, int n, float a, float b);
double gsl_rng_uniform_range(const gsl_rng *gsGen, double a, double b);
__global__ void addBiasKernel(float *z, float *b, int n, int c);
cublasStatus_t cublasDenseForward(cublasHandle_t cublasHandle, float *z,
        float *x, float *w, float *b, int n, int c, int h);
__global__ void fillOnesKernel(float *arr, int n);
cublasStatus_t cublasDenseBackward(cublasHandle_t cublasHandle, float *dz,
        float *x, float *dx, float *w, float *dw, float *db,int n,int c,int h);
__global__ void adamUpdateKernel(float* __restrict__ param,
        const float* __restrict__ grad, float* __restrict__ m,
        float* __restrict__ v, float lr, float beta1, float beta2,
        float epsilon, float bc1, float bc2, int n);
cudaError_t cudaAdamUpdate(float* param, const float* grad, float* m,
        float* v, float baseLr, float beta1, float beta2, float beta1Pow,
        float beta2Pow, float eps, int n, uint64_t step, int warmupSteps);
void printMatrix(float *data, uint32_t dim, uint32_t batch, uint32_t c,
        uint32_t h, uint32_t w);
void LoadModel(void);
void SaveModel(void);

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
  * 函数功能：cuda内核批量置1函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：
  */
__global__ void fillOnesKernel(float *arr, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {arr[idx] = 1.0f;}
}

/**
  * 函数功能：CUDA GPU 反向全连接层推理
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：
  */
cublasStatus_t cublasDenseBackward(cublasHandle_t cublasHandle, float *dz,
        float *x, float *dx, float *w, float *dw, float *db,int n,int c,int h)
{
    float *ones; int blockSize = 256;
    CHECK_CUDA(cudaMalloc(&ones, n*sizeof(float)));
    int gridSize = (n + blockSize - 1) / blockSize;
    fillOnesKernel<<<gridSize, blockSize>>>(ones, n);
    cudaError_t cudaErr = cudaDeviceSynchronize();
    if (cudaErr != cudaSuccess) {return CUBLAS_STATUS_INTERNAL_ERROR;}
    const float alpha = 1.0f, beta = 0.0f;

    cublasStatus_t status = cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_T,
        h, c, n, &alpha, x, h, dz, c, &beta, dw, h);
    if (status != CUBLAS_STATUS_SUCCESS) {return status;}

    status = cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, c, 1, n,
        &alpha, dz, c, ones, n, &beta, db, c);
    if (status != CUBLAS_STATUS_SUCCESS) {return status;}

    status = cublasSgemm(cublasHandle, CUBLAS_OP_N, CUBLAS_OP_N, h, n, c,
        &alpha, w, h, dz, c, &beta, dx, h);
    if (status != CUBLAS_STATUS_SUCCESS) {return status;}

    cudaFree(ones);
    return CUBLAS_STATUS_SUCCESS;
}

/**
  * 函数功能：cuda内核Adam优化器函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：
  */
__global__ void adamUpdateKernel(float* __restrict__ param,
        const float* __restrict__ grad, float* __restrict__ m,
        float* __restrict__ v, float lr, float beta1, float beta2,
        float epsilon, float bc1, float bc2, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float g = grad[idx];
        float m_new = beta1 * m[idx] + (1.0f - beta1) * g;
        float v_new = beta2 * v[idx] + (1.0f - beta2) * g * g;

        float m_hat = m_new / bc1;
        float v_hat = v_new / bc2;

        param[idx] -= lr * m_hat / (sqrtf(v_hat) + epsilon);

        m[idx] = m_new; v[idx] = v_new;
    }
}

/**
  * 函数功能：CUDA GPU Adam优化器参数更新
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：
  */
cudaError_t cudaAdamUpdate(float* param, const float* grad, float* m,
        float* v, float baseLr, float beta1, float beta2, float beta1Pow,
        float beta2Pow, float eps, int n, uint64_t step, int warmupSteps)
{
    float lr = baseLr;
    if (step < warmupSteps) {lr = baseLr * (float(step) / float(warmupSteps));}

    float bias1Correction = 1.0f - beta1Pow;
    float bias2Correction = 1.0f - beta2Pow;

    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;
    
    adamUpdateKernel<<<gridSize, blockSize>>>(param, grad, m, v, lr, beta1,
        beta2, eps, bias1Correction, bias2Correction, n);
    cudaError_t cudaErr = cudaDeviceSynchronize();
    return cudaErr;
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
            printf("%f ", data[in]);
        }
        printf("\r\n");
    }
    else if(dim == 2)
    {
        for(uint32_t in = 0; in < batch; in++)
        {
            for(uint32_t ic = 0; ic < c; ic++)
            {
                uint32_t index = in*c + ic;
                printf("%f ", data[index]);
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
                    printf("%f ", data[index]);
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
  * 函数功能：保存当前的Model参数
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：
  */
void SaveModel(void)
{
    FILE *fp = NULL;
    const char *filename = MODEL_FILE;
    fp = fopen(filename, "wb");
    if(fp == NULL){printf("error opening model file!\r\n");}

    fwrite(h_w1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fwrite(h_b1, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b2, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b3, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b4, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b5, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b6, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_b7, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_w8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fwrite(h_b8, sizeof(float), DNSE_OPUT_C, fp);

    fwrite(h_Mw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fwrite(h_Mb1, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb2, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb3, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb4, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb5, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb6, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb7, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Mw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fwrite(h_Mb8, sizeof(float), DNSE_OPUT_C, fp);

    fwrite(h_Vw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    fwrite(h_Vb1, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb2, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb3, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb4, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb5, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb6, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb7, sizeof(float), DNSE_ACTV_C, fp);
    fwrite(h_Vw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    fwrite(h_Vb8, sizeof(float), DNSE_OPUT_C, fp);
    fwrite(&beta1Pow, sizeof(float), 1, fp);
    fwrite(&beta2Pow, sizeof(float), 1, fp);
    fwrite(&iter_b, sizeof(uint64_t), 1, fp);

    int ModelFileClose;
    ModelFileClose = fclose(fp);
    if(ModelFileClose == 0){printf("model file has been closed~\r\n");}
    else{printf("error closing model file!\r\n");}
}

/**
  * 函数功能：执行Model训练
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：(1f)-> | ->(2f)
            (1b)<- | <-(2b)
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

    const float alpha = 1.0f, beta = 0.0f;INIT_TANH(1); // ReLU setting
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

#ifdef LOAD_MODEL
    LoadModel();
    CPY_LOAD(1);CPY_LOAD(2);CPY_LOAD(3);CPY_LOAD(4);
    CPY_LOAD(5);CPY_LOAD(6);CPY_LOAD(7);CPY_LOAD(8);
#endif
    /*----------------- Backward Pass ---------------------------------------*/
#define INIT_MEM_BW(name) \
float *d_dw##name, *d_db##name, *d_dz##name, *d_dh##name; \
CHECK_CUDA(cudaMalloc((void**)&d_dw##name, \
DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_db##name, DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_dz##name, BATCH*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_dh##name, BATCH*DNSE_ACTV_C*sizeof(float)));

    // layer8_bw
    float *d_dy, *d_dw8, *d_db8;
    CHECK_CUDA(cudaMalloc((void**)&d_dy, BATCH*DNSE_OPUT_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_dw8,
            DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_db8, DNSE_OPUT_C*sizeof(float)));

    INIT_MEM_BW(7);INIT_MEM_BW(6);INIT_MEM_BW(5);INIT_MEM_BW(4);
    INIT_MEM_BW(3);INIT_MEM_BW(2);

    // layer1_bw
    float *d_dx, *d_dw1, *d_db1, *d_dz1, *d_dh1;
    CHECK_CUDA(cudaMalloc((void**)&d_dx, BATCH*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_dw1,
            DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_db1, DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_dz1, BATCH*DNSE_ACTV_C*sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_dh1, BATCH*DNSE_ACTV_C*sizeof(float)));
    
/*--------------------执行神经网络模型---------------------------------------*/
    FILE *fp = NULL;
    const char *OputFile = OPUT_FILE;
    fp = fopen(OputFile, "w");
    if(fp == NULL){printf("error opening output file!\r\n");}

    double b2_R[BATCH], b2_I[BATCH], omega[BATCH], mu[BATCH], zeta[BATCH],
           gamma[BATCH];
    double dym_R[BATCH], dym_I[BATCH], loss[BATCH];

    for (uint64_t iter_i = iter_b; iter_i < Iter; ++ iter_i)
    {
        /*------------- Forward Pass ----------------------------------------*/
#define NORM(x, lo, hi) (2.0f * (((x) - (lo)) / ((hi) - (lo))) - 1.0f)

#define EXEC_DNSE(name, next) \
CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z##name, d_h##next, \
d_w##name, d_b##name, BATCH, DNSE_ACTV_C, DNSE_ACTV_C));

#define EXEC_TANH(name) \
CHECK_CUDNN(cudnnActivationForward(cudnnHandle, tanh##name##Desc, &alpha, \
z##name##Desc, d_z##name, &beta, z##name##Desc, d_h##name));

        for (int i = 0; i < BATCH; ++i)
        {
            double f1_A, b2_A, b2_p;
            f1_A = gsl_rng_uniform_range(gsGen, 0.0, MAX_AMPLITUDE);
            b2_A = gsl_rng_uniform_range(gsGen, 0.0, MAX_AMPLITUDE);
            b2_p = gsl_rng_uniform_range(gsGen, -MAX_PHASE, MAX_PHASE);
            b2_R[i] = b2_A*cos(b2_p); b2_I[i] = b2_A*sin(b2_p);
            omega[i] = gsl_rng_uniform_range(gsGen, MIN_OMEGA, MAX_OMEGA);
            mu[i] = gsl_rng_uniform_range(gsGen, MIN_MU, MAX_MU);
            zeta[i] = gsl_rng_uniform_range(gsGen, MIN_ZETA, MAX_ZETA);
            gamma[i] 
                = gsl_rng_uniform_range(gsGen, MIN_GAMMA, MAX_GAMMA)*f1_A*f1_A;

            int offset = i * IPUT_DNSE_C;
            h_x[offset+0] = (float)b2_R[i];
            h_x[offset+1] = (float)(-b2_I[i]);
            h_x[offset+2] = (float)NORM(omega[i], MIN_OMEGA, MAX_OMEGA);
            h_x[offset+3] = (float)NORM(mu[i], MIN_MU, MAX_MU);
            h_x[offset+4] = (float)NORM(zeta[i], MIN_ZETA, MAX_ZETA);
            h_x[offset+5] = (float)NORM(gamma[i], MIN_GAMMA, MAX_GAMMA);
        }
        CHECK_CUDA(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x, d_w1, d_b1,
            BATCH, DNSE_ACTV_C, IPUT_DNSE_C));EXEC_TANH(1);
        EXEC_DNSE(2, 1);EXEC_TANH(2);EXEC_DNSE(3, 2);EXEC_TANH(3);
        EXEC_DNSE(4, 3);EXEC_TANH(4);EXEC_DNSE(5, 4);EXEC_TANH(5);
        EXEC_DNSE(6, 5);EXEC_TANH(6);EXEC_DNSE(7, 6);EXEC_TANH(7);
        CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7, d_w8, d_b8,
            BATCH, DNSE_OPUT_C, DNSE_ACTV_C));

        CHECK_CUDA(cudaMemcpy(h_y, d_z8, sizeof(h_y), cudaMemcpyDeviceToHost));
//        printMatrix(h_x, 2, BATCH, IPUT_DNSE_C, 0, 0);
//        printMatrix(h_y, 2, BATCH, DNSE_OPUT_C, 0, 0);
        /*------------- Analytical loss UPD ---------------------------------*/
    for (int i = 0; i < BATCH; ++i)
        {
            int offset = i * DNSE_OPUT_C;
            int status = analyticalLoss(b2_R[i], -b2_I[i], omega[i], mu[i],
                zeta[i], gamma[i], (double)h_y[offset+0],(double)h_y[offset+1],
                &dym_R[i], &dym_I[i], &loss[i]);
            if(status != 1){printf("Error in analyticalLoss at batch %d\n",i);}

            h_dy[offset+0] = (float)dym_R[i]; h_dy[offset+1] = (float)dym_I[i];
        }
    if (iter_i % ITER_INTERVAL == (ITER_INTERVAL - 1))
    {
        fprintf(fp, "%ld,%8.4f,%8.4f,%8.4f,%8.4f\n", iter_i, loss[0],
                loss[1], loss[2], loss[3]);
    }
//        printMatrix(h_dy, 2, BATCH, DNSE_OPUT_C, 0, 0);
        /*------------- Backward Pass ---------------------------------------*/
#define EXEC_DNSE_BW(name, last) \
CHECK_CUBLAS(cublasDenseBackward(cublasHandle, d_dz##name, d_h##last, \
d_dh##last, d_w##name, d_dw##name, d_db##name,BATCH,DNSE_ACTV_C,DNSE_ACTV_C));

#define EXEC_TANH_BW(name) \
CHECK_CUDNN(cudnnActivationBackward(cudnnHandle, tanh##name##Desc, &alpha, \
z##name##Desc, d_h##name, z##name##Desc, d_dh##name, \
z##name##Desc, d_z##name, &beta, z##name##Desc, d_dz##name));

        CHECK_CUDA(cudaMemcpy(d_dy,h_dy,sizeof(h_dy),cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasDenseBackward(cublasHandle, d_dy, d_h7, d_dh7,
            d_w8, d_dw8, d_db8, BATCH, DNSE_OPUT_C, DNSE_ACTV_C));
        EXEC_TANH_BW(7);EXEC_DNSE_BW(7, 6);EXEC_TANH_BW(6);EXEC_DNSE_BW(6, 5);
        EXEC_TANH_BW(5);EXEC_DNSE_BW(5, 4);EXEC_TANH_BW(4);EXEC_DNSE_BW(4, 3);
        EXEC_TANH_BW(3);EXEC_DNSE_BW(3, 2);EXEC_TANH_BW(2);EXEC_DNSE_BW(2, 1);
        EXEC_TANH_BW(1);
        CHECK_CUBLAS(cublasDenseBackward(cublasHandle, d_dz1, d_x, d_dx,
            d_w1, d_dw1, d_db1, BATCH, DNSE_ACTV_C, IPUT_DNSE_C));
        /*------------- Model Update ----------------------------------------*/
#define UPDT_WEGT(name) \
CHECK_CUDA(cudaAdamUpdate(d_w##name, d_dw##name, d_Mw##name, d_Vw##name, \
ADAM_LRATE, ADAM_BETA1, ADAM_BETA2, beta1Pow, beta2Pow, ADAM_EPSILON, \
DNSE_ACTV_C*DNSE_ACTV_C, iter_i, ITER_WARMUP)); \
CHECK_CUDA(cudaAdamUpdate(d_b##name, d_db##name, d_Mb##name, d_Vb##name, \
ADAM_LRATE, ADAM_BETA1, ADAM_BETA2, beta1Pow, beta2Pow, ADAM_EPSILON, \
DNSE_ACTV_C,iter_i, ITER_WARMUP));

        beta1Pow *= ADAM_BETA1; beta2Pow *= ADAM_BETA2;
        CHECK_CUDA(cudaAdamUpdate(d_w8,d_dw8,d_Mw8,d_Vw8,ADAM_LRATE,ADAM_BETA1,
            ADAM_BETA2,beta1Pow,beta2Pow,ADAM_EPSILON,DNSE_OPUT_C*DNSE_ACTV_C,
            iter_i,ITER_WARMUP));
        CHECK_CUDA(cudaAdamUpdate(d_b8,d_db8,d_Mb8,d_Vb8,ADAM_LRATE,ADAM_BETA1,
            ADAM_BETA2, beta1Pow, beta2Pow, ADAM_EPSILON, DNSE_OPUT_C, iter_i,
            ITER_WARMUP));
        UPDT_WEGT(7);UPDT_WEGT(6);UPDT_WEGT(5);
        UPDT_WEGT(4);UPDT_WEGT(3);UPDT_WEGT(2);
        CHECK_CUDA(cudaAdamUpdate(d_w1,d_dw1,d_Mw1,d_Vw1,ADAM_LRATE,ADAM_BETA1,
            ADAM_BETA2,beta1Pow,beta2Pow,ADAM_EPSILON,DNSE_ACTV_C*IPUT_DNSE_C,
            iter_i,ITER_WARMUP));
        CHECK_CUDA(cudaAdamUpdate(d_b1,d_db1,d_Mb1,d_Vb1,ADAM_LRATE,ADAM_BETA1,
            ADAM_BETA2, beta1Pow, beta2Pow, ADAM_EPSILON, DNSE_ACTV_C, iter_i,
            ITER_WARMUP));
        /*------------- Extra Process ---------------------------------------*/
#define CPY_SAVE(name) \
CHECK_CUDA(cudaMemcpy(h_w##name, d_w##name, sizeof(h_w##name), \
cudaMemcpyDeviceToHost)); \
CHECK_CUDA(cudaMemcpy(h_b##name, d_b##name, sizeof(h_b##name), \
cudaMemcpyDeviceToHost)); \
CHECK_CUDA(cudaMemcpy(h_Mw##name, d_Mw##name, sizeof(h_Mw##name), \
cudaMemcpyDeviceToHost)); \
CHECK_CUDA(cudaMemcpy(h_Mb##name, d_Mb##name, sizeof(h_Mb##name), \
cudaMemcpyDeviceToHost)); \
CHECK_CUDA(cudaMemcpy(h_Vw##name, d_Vw##name, sizeof(h_Vw##name), \
cudaMemcpyDeviceToHost)); \
CHECK_CUDA(cudaMemcpy(h_Vb##name, d_Vb##name, sizeof(h_Vb##name), \
cudaMemcpyDeviceToHost));

        // 输出执行结果
        if  (iter_i%ITER_INTERVAL == (ITER_INTERVAL-1))
        {
//            double b1_R, b1_I, f2_R, f2_I;
//            int status = analyticalSol(f1_R[0], f1_I[0], b2_R[0], b2_I[0],
//                    omega[0], mu[0], zeta[0], gamma[0], &b1_R, &b1_I, &f2_R,
//                    &f2_I);
//            if (status != 1){printf("Error in analyticalSol at batch check");}
            printf("Iter=%ld, ", iter_i);
            printf("loss=%8.4f, ym_R=%8.4f, ym_I=%8.4f, omega=%8.4f, mu=%8.4f,"
                " zeta=%8.4f, gamma=%8.4f\r\n", loss[0], h_y[0], h_y[1],
                omega[0], mu[0], zeta[0], gamma[0]);
        }
        // 保存当前模型
        if  (iter_i%ITER_SAVE == (ITER_SAVE-1))
        {
            CPY_SAVE(8);CPY_SAVE(7);CPY_SAVE(6);CPY_SAVE(5);
            CPY_SAVE(4);CPY_SAVE(3);CPY_SAVE(2);CPY_SAVE(1);
            iter_b = iter_i + 1;
            SaveModel();
        }
#ifdef PLOT_MODEL
        // 绘制当前模型图像
        if  (iter_i%ITER_PLOT == (ITER_PLOT-1))
        {
            // 绘制当前模型图像
            FILE *fp1 = NULL;
            char *PlotFile = PLOT_FILE;
            fp1 = fopen(PlotFile, "wb");
            if(fp1 == NULL){printf("error opening plot file!\r\n");}


            int PlotFileClose;
            PlotFileClose = fclose(fp1);
            if(PlotFileClose == 0){printf("plot file has been closed~\r\n");}
            else{printf("error closing Plot file!\r\n");}

            #define COMMANDSNUM 21
            char commandOutput[1024];
            snprintf(commandOutput, sizeof(commandOutput),
                "set output 'iter%ld.svg'", iter_i);
            char commandInput[1024];
            snprintf(commandInput, sizeof(commandInput),
                "splot '%s' using 1:2:3 w l t 'b2_{Amplitude}=0.00', \
                '%s' using 1:2:4 w l t 'b2_{Amplitude}=0.33', \
                '%s' using 1:2:5 w l t 'b2_{Amplitude}=0.66', \
                '%s' using 1:2:6 w l t 'b2_{Amplitude}=1.00'",
                PLOT_FILE, PLOT_FILE, PLOT_FILE, PLOT_FILE);
            char *GnuCommands[COMMANDSNUM] = {"set term svg size 640, 480",
                commandOutput,
                "unset key",
                "set xlabel '{/Symbol W}'",
                "set ylabel 'b2_P'",
                "set zlabel 'f2_R'",
                "set xrange [0.0:30.0]",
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
            gnupipe = popen("gnuplot -persist", "w");
                                             // "w"为打开一个可供写入的新文件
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
        }
#endif
    }

    int OputFileClose;
    OputFileClose = fclose(fp);
    if(OputFileClose == 0){printf("output file has been closed~\r\n");}
    else{printf("error closing output file!\r\n");}

/*--------------------解除神经网络模型---------------------------------------*/
#define FREE_MEM(name) \
cudaFree(d_w##name);cudaFree(d_b##name);cudaFree(d_z##name); \
cudaFree(d_h##name);cudaFree(d_dw##name);cudaFree(d_db##name); \
cudaFree(d_dz##name);cudaFree(d_dh##name); \
cudaFree(d_Mw##name);cudaFree(d_Mb##name);cudaFree(d_Vw##name); \
cudaFree(d_Vb##name)

    cudnnDestroy(cudnnHandle);
    cublasDestroy(cublasHandle);
    cudaFree(d_x);cudaFree(d_dx);
    FREE_MEM(1);FREE_MEM(2);FREE_MEM(3);FREE_MEM(4);FREE_MEM(5);
    FREE_MEM(6);FREE_MEM(7);
    cudaFree(d_w8);cudaFree(d_b8);cudaFree(d_dw8);cudaFree(d_db8);
    cudaFree(d_z8);cudaFree(d_dy);
    cudaFree(d_Mw8);cudaFree(d_Mb8);cudaFree(d_Vw8);cudaFree(d_Vb8);
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/




