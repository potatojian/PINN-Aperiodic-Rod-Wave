/* header -------------------------------------------------------------------*/
/**
  * 文件名称：dense.cu
  * 日    期：2025/02/05
  * 作    者：mrpotato
  * 简    述：
  */

/* includes -----------------------------------------------------------------*/
#include "basic.h"
#include "dense.h"
#include "analytical.h"
#include "ga.h"

/* typedef ------------------------------------------------------------------*/
typedef struct
{
    double max_Dx;
    double max_Dr;
    int active_count;
    int strict_count;
    int plateau_count;
    int pad;
} _step_stats;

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

/* population */
extern float DNAlist[NUM_I][NUM_DNA];// [sx]*3 [m][k][c]*4 [z] [适应度]
/* arrange */
extern _fitness_tag fitnessTag[NUM_I];
extern float incidenceList[NUM_S];

/* function prototypes ------------------------------------------------------*/
/* cuDNNhandle */
__device__ inline void atomicMaxDouble(double *addr, double val);
__global__ void kernelScaleUniform(float *data, int n, float a, float b);
curandStatus_t curandGenerateUniformRange(curandGenerator_t cuGen,
        float *output, int n, float a, float b);
__global__ void kernelAddBias(float *z, float *b, int n, int c);
cublasStatus_t cublasDenseForward(cublasHandle_t cublasHandle, float *z,
        float *x, float *w, float *b, int n, int c, int h);
__global__ void kernelInitSubBatch(const double *d_omega_vec,
        const double *d_sub_mK_ratio, const double *d_sub_kx,
        const double *d_sub_mu, const double *d_sub_zeta, double *d_Omega,
        double *d_mu, double *d_zeta, double *d_phase_R, double *d_phase_I,
        double *d_f1_R, double *d_f1_I, double *d_b1_R, double *d_b1_I,
        double *d_f2_R, double *d_f2_I, double *d_b2_R, double *d_b2_I,
        char *d_sys_done, double *d_sys_rel_dx, double *d_sys_rel_dr,
        int cur_L, int num_sys);
__global__ void kernelBuildInput(float *d_x, char *d_inv,
        const char *d_sys_done, const double *d_f1_R, const double *d_f1_I,
        const double *d_b2_R, const double *d_b2_I, const double *d_Omega,
        const double *d_mu, const double *d_zeta, int cur_batch);
__global__ void kernelRecoverAndUpdate(const float *d_z8, const char *d_inv,
        char *d_sys_done, const double *d_Omega, const double *d_mu,
        const double *d_zeta, const double *d_phase_R, const double *d_phase_I,
        double *d_f1_R, double *d_f1_I, double *d_b1_R, double *d_b1_I,
        double *d_f2_R, double *d_f2_I, double *d_b2_R, double *d_b2_I,
        double *d_sys_rel_dx, double *d_sys_rel_dr, float *d_sys_dx_ring,
        _step_stats *d_stats, int iter, int num_sys);
__global__ void kernelExtractTrans(const double *d_f1_R, const double *d_f1_I,
        const double *d_f2_R, const double *d_f2_I, double *d_trans,
        int num_sys);
void nnPrintMatrix(float *data, uint32_t dim, uint32_t batch, uint32_t c,
        uint32_t h, uint32_t w);
void nnLoadModel(void);

/* public */
void nnExecuteModel(uint64_t Iter, curandGenerator_t cuGen, gsl_rng *gsGen);

/* user code ----------------------------------------------------------------*/
/* user code begin 3*/
/**
  * 函数功能：CUDA 设备端双精度浮点数原子求最大值函数
  * 输入参数：double *addr - 全局显存中的目标双精度变量地址；
  *           double val - 待比较并更新的候选双精度数值；
  * 返 回 值：无
  * 相关变量：d_max_stats
  * 说    明：利用 64 位整型 atomicCAS 循环实现无数据竞争的全局最大值更新
  */
__device__ inline void atomicMaxDouble(double *addr, double val)
{
    if (val <= *addr) {return;}
    unsigned long long int *addr_ull = (unsigned long long int *)addr;
    unsigned long long int old = *addr_ull, assumed;
    do
    {
        assumed = old;
        if (__longlong_as_double(assumed) >= val) {break;}
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
}

/**
  * 函数功能：cuda内核缩放函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：把(0, 1]的随机数缩放到[a, b)
  */
__global__ void kernelScaleUniform(float *data, int n, float a, float b)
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
        kernelScaleUniform<<<gridSize, blockSize>>>(output, n, a, b);
        cudaError_t cudaErr = cudaDeviceSynchronize();
        if (cudaErr != cudaSuccess) {return CURAND_STATUS_INTERNAL_ERROR;}
        else {return CURAND_STATUS_SUCCESS;}
    }
}

/**
  * 函数功能：cuda内核添加偏置函数
  * 输入参数：
  * 返 回 值：无
  * 相关变量：
  * 说    明：把一维偏置b添加到二维输出值z的每一个BATCH中
  */
__global__ void kernelAddBias(float *z, float *b, int n, int c)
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
    kernelAddBias<<<gridSize, blockSize>>>(z, b, n, c);
    cudaError_t cudaErr = cudaGetLastError();
    if (cudaErr != cudaSuccess) {return CUBLAS_STATUS_INTERNAL_ERROR;}
    const float alpha = 1.0f, beta = 1.0f;
    cublasStatus_t status = cublasSgemm(cublasHandle, CUBLAS_OP_T, CUBLAS_OP_N,
        c, n, h, &alpha, w, h, x, h, &beta, z, c);
    return status;
}

/**
  * 函数功能：CUDA 内核初始化当代全频点与全种群波场及系统参数
  * 输入参数：const double *d_omega_vec - 物理角频率网格数组 [N_FREQ]；
  *           const double *d_sqrt_mK_ratio - 个体 sqrt(m/K) 数组 [NUM_I*NUM_R]；
  *           const double *d_pop_kx - 个体相位系数数组 [NUM_I*(NUM_R-1)]；
  *           const double *d_pop_mu - 个体无量纲阻抗比 [NUM_I*NUM_R]；
  *           const double *d_pop_zeta - 个体无量纲阻尼比 [NUM_I*NUM_R]；
  *           double *d_Omega, *d_mu, *d_zeta - 全局单元无量纲参数数组 [BATCH]；
  *           double *d_phase_R, *d_phase_I - 单元间相位传递因子实虚部 [BATCH]；
  *           double *d_f1_R..*d_b2_I - 四列波场状态实虚部数组 [BATCH]；
  *           int *d_active_sys - 活跃系统索引队列 [N_SYS]；
  * 返 回 值：无
  * 相关变量：N_SYS, NUM_I, NUM_R
  * 说    明：单线程对应 1 个独立四振子系统 (O, Id)，预计算全频点无量纲参数、
  *           相邻振子相位传递因子 exp(i*k*x) 并置入左端入射边界条件
  */
__global__ void kernelInitSubBatch(const double *d_omega_vec,
        const double *d_sub_mK_ratio, const double *d_sub_kx,
        const double *d_sub_mu, const double *d_sub_zeta, double *d_Omega,
        double *d_mu, double *d_zeta, double *d_phase_R, double *d_phase_I,
        double *d_f1_R, double *d_f1_I, double *d_b1_R, double *d_b1_I,
        double *d_f2_R, double *d_f2_I, double *d_b2_R, double *d_b2_I,
        char *d_sys_done, double *d_sys_rel_dx, double *d_sys_rel_dr,
        int cur_L, int num_sys)
{
    int sys_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (sys_id >= num_sys) {return;}

    int O = sys_id / cur_L;
    int L = sys_id % cur_L;
    int base_idx = sys_id * NUM_R;
    double w = d_omega_vec[O];

    d_sys_done[sys_id]   = 0;
    d_sys_rel_dx[sys_id] = 0.0;
    d_sys_rel_dr[sys_id] = 0.0;

    for (int R = 0; R < NUM_R; ++R)
    {
        int idx = base_idx + R;
        int p_idx = L * NUM_R + R;
        double om = w * d_sub_mK_ratio[p_idx];

        d_Omega[idx] = om;
        d_mu[idx] = d_sub_mu[p_idx];
        d_zeta[idx] = d_sub_zeta[p_idx];

        if (R < NUM_R - 1)
        {
            double angle = om * d_sub_kx[L*(NUM_R-1)+R];
            d_phase_R[idx] = cos(angle);
            d_phase_I[idx] = sin(angle);
        }

        d_f1_R[idx] = (R == 0) ? 0.987 : 0.0;
        d_f1_I[idx] = (R == 0) ? 0.123 : 0.0;
        d_b1_R[idx] = 0.0; d_b1_I[idx] = 0.0;
        d_f2_R[idx] = 0.0; d_f2_I[idx] = 0.0;
        d_b2_R[idx] = 0.0; d_b2_I[idx] = 0.0;
    }
}

/**
  * 函数功能：CUDA 内核直接在显存中为未收敛系统构造 5 通道归一化网络输入 d_x
  * 输入参数：float *d_x - 网络输入层显存张量 [cur_batch*5]；
  *           char *d_inv - 主导波方向镜像标志数组 [cur_batch]；
  *           const char *d_sys_done - 单系统收敛冻结标志数组 [num_sys]；
  *           const double *d_f1_R..*d_zeta - 当前步波场与无量纲参数 [cur_batch]；
  *           int cur_batch - 当前子批次总单元数；
  * 返 回 值：无
  * 相关变量：IPUT_DNSE_C, MIN_OMEGA, MAX_OMEGA, MIN_MU, MAX_MU, MIN_ZETA, MAX_ZETA
  * 说    明：已收敛系统 (d_sys_done != 0) 直接跳过输入重复组装；未收敛系统写入 d_x
  */
__global__ void kernelBuildInput(float *d_x, char *d_inv,
        const char *d_sys_done, const double *d_f1_R, const double *d_f1_I,
        const double *d_b2_R, const double *d_b2_I, const double *d_Omega,
        const double *d_mu, const double *d_zeta, int cur_batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cur_batch) { return; }

    // 已收敛系统保持冻结，跳过重复的输入组装计算
    if (d_sys_done[idx / NUM_R]) {return;}

    cuDoubleComplex f1 = make_cuDoubleComplex(d_f1_R[idx], d_f1_I[idx]);
    cuDoubleComplex b2 = make_cuDoubleComplex(d_b2_R[idx], d_b2_I[idx]);
    cuDoubleComplex ratio = make_cuDoubleComplex(0.0, 0.0);

    double abs_f1 = cuCabs(f1);
    double abs_b2 = cuCabs(b2);

    if (abs_f1 > abs_b2)
    {
        if (abs_f1 != 0.0) {ratio = cuCdiv(b2, f1);}
        d_inv[idx] = 0;
    }
    else
    {
        if (abs_b2 != 0.0) {ratio = cuCdiv(f1, b2);}
        d_inv[idx] = 1;
    }

#define NORM(x, lo, hi) (2.0f * (((x) - (lo)) / ((hi) - (lo))) - 1.0f)

    int offset = idx * IPUT_DNSE_C;
    d_x[offset + 0] = (float)cuCreal(ratio);
    d_x[offset + 1] = (float)(-cuCimag(ratio));
    d_x[offset + 2] = (float)NORM(d_Omega[idx], MIN_OMEGA, MAX_OMEGA);
    d_x[offset + 3] = (float)NORM(d_mu[idx], MIN_MU, MAX_MU);
    d_x[offset + 4] = (float)NORM(d_zeta[idx], MIN_ZETA, MAX_ZETA);
}

/**
  * 函数功能：CUDA 内核执行未收敛系统波场还原、单系统双层收敛冻结与全局残差归约
  * 输入参数：const float *d_z8               - 第 8 层网络预测输出 [cur_batch*2]；
  *           const char *d_inv               - 主导波方向镜像标志数组 [cur_batch]；
  *           char *d_sys_done                - 单系统收敛状态 (0:迭代, 1:严格, 2:平台)；
  *           const double *d_Omega..*d_phase_I - 单元无量纲参数与相位传递因子；
  *           double *d_f1_R..*d_b2_I         - 四列波场状态实虚部数组 [cur_batch]；
  *           double *d_sys_rel_dx, *d_sys_rel_dr - 单系统归一化残差缓存 [num_sys]；
  *           float *d_sys_dx_ring            - 单系统专属环形历史缓冲区 [STAG_WINDOW*num_sys]；
  *           _step_stats *d_stats            - 全局最坏残差及活跃/严格/平台系统计数；
  *           int iter, int num_sys           - 当前迭代步索引与系统总数；
  * 返 回 值：无
  * 相关变量：RELAX_ALPHA, THR_DX, THR_DR, STAG_CAP_DX, STAG_CAP_DR, STAG_WINDOW, EPS_NORM
  * 说    明：冻结已收敛系统的波场状态防止近似噪声漂移；对未收敛系统独立执行严格收敛与
  *           专属滑动窗口平台收敛判定，并归约全系统最坏残差与剩余活跃系统数
  */
__global__ void kernelRecoverAndUpdate(const float *d_z8, const char *d_inv,
        char *d_sys_done, const double *d_Omega, const double *d_mu,
        const double *d_zeta, const double *d_phase_R, const double *d_phase_I,
        double *d_f1_R, double *d_f1_I, double *d_b1_R, double *d_b1_I,
        double *d_f2_R, double *d_f2_I, double *d_b2_R, double *d_b2_I,
        double *d_sys_rel_dx, double *d_sys_rel_dr, float *d_sys_dx_ring,
        _step_stats *d_stats, int iter, int num_sys)
{
    __shared__ double s_dx[256];
    __shared__ double s_dr[256];

    int tid = threadIdx.x;
    int sys_id = blockIdx.x * blockDim.x + tid;
    double rel_dx = 0.0, rel_dr = 0.0;

    if (sys_id < num_sys)
    {
        rel_dx = d_sys_rel_dx[sys_id];
        rel_dr = d_sys_rel_dr[sys_id];

        // 仅对尚未收敛的系统还原出射波、传递相位并更新其专属滑动窗口
        if (!d_sys_done[sys_id])
        {
            int base_idx = sys_id * NUM_R;
            double step_sq[NUM_R];

            // 1. 统一用当前轮次的 f1, b2 调用 analyticalRcovr 还原出射波 b1, f2 并欠松弛更新
            for (int B = 0; B < NUM_R; ++B)
            {
                int idx = base_idx + B;
                int offset = idx * DNSE_OPUT_C;
                double ym_B = (double)d_z8[offset + 0];
                double ym_D = (double)d_z8[offset + 1];

                double b1_B = 0.0, b1_D = 0.0, f2_B = 0.0, f2_D = 0.0;
                if (!d_inv[idx])
                {
                    analyticalRcovr(d_Omega[idx], d_mu[idx], d_zeta[idx],
                        d_f1_R[idx], -d_f1_I[idx], d_b2_R[idx], -d_b2_I[idx],
                        ym_B, ym_D, &b1_B, &b1_D, &f2_B, &f2_D);
                }
                else
                {
                    analyticalRcovr(d_Omega[idx], d_mu[idx], d_zeta[idx],
                        d_b2_R[idx], -d_b2_I[idx], d_f1_R[idx], -d_f1_I[idx],
                        ym_B, ym_D, &f2_B, &f2_D, &b1_B, &b1_D);
                }

                double raw_b1_R = b1_B, raw_b1_I = -b1_D;
                double raw_f2_R = f2_B, raw_f2_I = -f2_D;

                double old_b1_R = d_b1_R[idx], old_b1_I = d_b1_I[idx];
                double old_f2_R = d_f2_R[idx], old_f2_I = d_f2_I[idx];

                double db_r = raw_b1_R-old_b1_R, db_i = raw_b1_I-old_b1_I;
                double df_r = raw_f2_R-old_f2_R, df_i = raw_f2_I-old_f2_I;
                step_sq[B] = db_r*db_r + db_i*db_i + df_r*df_r + df_i*df_i;

                d_b1_R[idx] = (1.0-RELAX_ALPHA)*old_b1_R+RELAX_ALPHA*raw_b1_R;
                d_b1_I[idx] = (1.0-RELAX_ALPHA)*old_b1_I+RELAX_ALPHA*raw_b1_I;
                d_f2_R[idx] = (1.0-RELAX_ALPHA)*old_f2_R+RELAX_ALPHA*raw_f2_R;
                d_f2_I[idx] = (1.0-RELAX_ALPHA)*old_f2_I+RELAX_ALPHA*raw_f2_I;
            }

            // 2. 向相邻单元传递相位更新 f1, b2
            for (int B = 0; B < NUM_R; ++B)
            {
                int idx = base_idx + B;
                if (B > 0)
                {
                    cuDoubleComplex b1 = make_cuDoubleComplex(d_b1_R[idx], d_b1_I[idx]);
                    cuDoubleComplex ph = make_cuDoubleComplex(d_phase_R[idx-1], d_phase_I[idx-1]);
                    cuDoubleComplex mul = cuCmul(b1, ph);
                    d_b2_R[idx - 1] = cuCreal(mul);
                    d_b2_I[idx - 1] = cuCimag(mul);
                }
                if (B < NUM_R - 1)
                {
                    cuDoubleComplex f2 = make_cuDoubleComplex(d_f2_R[idx], d_f2_I[idx]);
                    cuDoubleComplex ph = make_cuDoubleComplex(d_phase_R[idx], d_phase_I[idx]);
                    cuDoubleComplex mul = cuCmul(f2, ph);
                    d_f1_R[idx + 1] = cuCreal(mul);
                    d_f1_I[idx + 1] = cuCimag(mul);
                }
            }

            // 3. 计算当前系统的统一无量纲 L2 相对残差
            double dx_num_sq = 0.0, state_den_sq = 0.0;
            double dr_num_sq = 0.0, field_den_sq = 0.0;
            for (int B = 0; B < NUM_R; ++B)
            {
                int idx = base_idx + B;
                dx_num_sq += step_sq[B];

                double b1_r = d_b1_R[idx], b1_i = d_b1_I[idx];
                double f2_r = d_f2_R[idx], f2_i = d_f2_I[idx];
                double f1_r = d_f1_R[idx], f1_i = d_f1_I[idx];
                double b2_r = d_b2_R[idx], b2_i = d_b2_I[idx];

                double out_sq = b1_r*b1_r + b1_i*b1_i + f2_r*f2_r + f2_i*f2_i;
                double in_sq = f1_r*f1_r + f1_i*f1_i + b2_r*b2_r + b2_i*b2_i;
                state_den_sq += out_sq;
                field_den_sq += (out_sq + in_sq);

                double res_r = (f1_r+b1_r) - (f2_r+b2_r);
                double res_i = (f1_i+b1_i) - (f2_i+b2_i);
                dr_num_sq += res_r*res_r + res_i*res_i;
            }

            rel_dx = sqrt(dx_num_sq) / (sqrt(state_den_sq) + EPS_NORM);
            rel_dr = sqrt(dr_num_sq) / (sqrt(field_den_sq) + EPS_NORM);

            d_sys_rel_dx[sys_id] = rel_dx;
            d_sys_rel_dr[sys_id] = rel_dr;

            // 写入该系统专属环形历史缓冲区（按 [ring_slot * num_sys + sys_id] 合并访存）
#if (STAG_WINDOW > 0)
            int ring_slot = iter % STAG_WINDOW;
            d_sys_dx_ring[(size_t)ring_slot*num_sys + sys_id] = (float)rel_dx;
#endif

            // Tier 1: 单系统严格收敛判定
            if ((rel_dx < THR_DX) && (rel_dr < THR_DR))
            {
                d_sys_done[sys_id] = 1;
                atomicSub(&d_stats->active_count, 1);
                atomicAdd(&d_stats->strict_count, 1);
            }
#if (STAG_WINDOW >= 2)
            // Tier 2: 单系统滑动窗口平台收敛判定（消除跨工况高本底遮蔽与多数点稀释）
            else if ((iter + 1 >= STAG_WINDOW)
                && (rel_dx < STAG_CAP_DX) && (rel_dr < STAG_CAP_DR))
            {
                const int HALF_WIN = STAG_WINDOW / 2;
                double min_prev = 1.0e30, sum_prev = 0.0;
                double min_curr = 1.0e30, sum_curr = 0.0;

                for (int k = iter-2*HALF_WIN+1; k <= iter-HALF_WIN; ++k)
                {
                    double v = (double)d_sys_dx_ring[(size_t)(k % STAG_WINDOW)*num_sys+sys_id];
                    if (v < min_prev) {min_prev = v;}
                    sum_prev += v;
                }
                for (int k = iter-HALF_WIN+1; k <= iter; ++k)
                {
                    double v = (double)d_sys_dx_ring[(size_t)(k % STAG_WINDOW)*num_sys+sys_id];
                    if (v < min_curr) {min_curr = v;}
                    sum_curr += v;
                }

                double mean_prev = sum_prev / HALF_WIN;
                double mean_curr = sum_curr / HALF_WIN;
                // 后半窗口最小值不再创出新低，且均值降幅小于 5%，认定该系统已进入网络近似本底
                if ((min_curr >= 0.98*min_prev) && (mean_curr >= 0.95*mean_prev))
                {
                    d_sys_done[sys_id] = 2;
                    atomicSub(&d_stats->active_count, 1);
                    atomicAdd(&d_stats->plateau_count, 1);
                }
            }
#endif
        }
    }

    // 4. 块内共享内存树状归约 + 跨块原子最大值汇总（包含已冻结系统的最终残差）
    s_dx[tid] = rel_dx;
    s_dr[tid] = rel_dr;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            if (s_dx[tid+stride] > s_dx[tid]) {s_dx[tid] = s_dx[tid+stride]; }
            if (s_dr[tid+stride] > s_dr[tid]) {s_dr[tid] = s_dr[tid+stride]; }
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        atomicMaxDouble(&d_stats->max_Dx, s_dx[0]);
        atomicMaxDouble(&d_stats->max_Dr, s_dr[0]);
    }
}

/**
  * 函数功能：CUDA 内核提取当前子批次所有系统的总透射率幅值
  * 输入参数：const double *d_f1_R, *d_f1_I - 左端入射波实部与虚部数组；
  *           const double *d_f2_R, *d_f2_I - 右端出射波实部与虚部数组；
  *           double *d_trans - 系统透射比幅值输出数组 [num_sys]；
  *           int num_sys - 当前子批次独立系统总数；
  * 返 回 值：无
  * 相关变量：NUM_R
  * 说    明：全部系统收敛或达最大步数后执行 1 次，并行计算 |f2_last / f1_first|
  */
__global__ void kernelExtractTrans(const double *d_f1_R, const double *d_f1_I,
        const double *d_f2_R, const double *d_f2_I, double *d_trans,
        int num_sys)
{
    int sys_id = blockIdx.x*blockDim.x+threadIdx.x;
    if (sys_id >= num_sys) {return;}

    int base_idx = sys_id*NUM_R;
    cuDoubleComplex f1 = make_cuDoubleComplex(d_f1_R[base_idx+0], d_f1_I[base_idx+0]);
    cuDoubleComplex f2 = make_cuDoubleComplex(d_f2_R[base_idx+NUM_R-1], d_f2_I[base_idx+NUM_R-1]);
    double abs_f1 = cuCabs(f1);
    d_trans[sys_id] = (abs_f1 > 0.0) ? (cuCabs(f2) / abs_f1) : 0.0;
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
void nnPrintMatrix(float *data, uint32_t dim, uint32_t batch, uint32_t c,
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
void nnLoadModel(void)
{
    FILE *fp = fopen(MODEL_FILE, "rb");
    if (fp == NULL)
    {
        fprintf(stderr, "error opening model file: %s!\r\n", MODEL_FILE);
        exit(EXIT_FAILURE);
    }

    size_t r = 0;
    r += fread(h_w1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    r += fread(h_b1, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b2, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b3, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b4, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b5, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b6, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_b7, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_w8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    r += fread(h_b8, sizeof(float), DNSE_OPUT_C, fp);

    r += fread(h_Mw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    r += fread(h_Mb1, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb2, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb3, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb4, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb5, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb6, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb7, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Mw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    r += fread(h_Mb8, sizeof(float), DNSE_OPUT_C, fp);

    r += fread(h_Vw1, sizeof(float), DNSE_ACTV_C * IPUT_DNSE_C, fp);
    r += fread(h_Vb1, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw2, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb2, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw3, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb3, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw4, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb4, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw5, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb5, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw6, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb6, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw7, sizeof(float), DNSE_ACTV_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb7, sizeof(float), DNSE_ACTV_C, fp);
    r += fread(h_Vw8, sizeof(float), DNSE_OPUT_C * DNSE_ACTV_C, fp);
    r += fread(h_Vb8, sizeof(float), DNSE_OPUT_C, fp);

    r += fread(&beta1Pow, sizeof(float), 1, fp);
    r += fread(&beta2Pow, sizeof(float), 1, fp);
    r += fread(&iter_b, sizeof(uint64_t), 1, fp);

    size_t param_cnt = (size_t)DNSE_ACTV_C * IPUT_DNSE_C + DNSE_ACTV_C
                     + 6ULL * ((size_t)DNSE_ACTV_C * DNSE_ACTV_C + DNSE_ACTV_C)
                     + (size_t)DNSE_OPUT_C * DNSE_ACTV_C + DNSE_OPUT_C;
    size_t expected_r = 3 * param_cnt + 3;

    if (r != expected_r || fgetc(fp) != EOF)
    {
        fprintf(stderr,
                "error: model.bin size mismatch (read %zu/%zu items, expected 75669544 bytes for 5-1024x7-2)!\r\n",
                r, expected_r);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    if (fclose(fp) == 0)
    {printf("model file loaded (iter_b=%lu)~\r\n", (unsigned long)iter_b);}
    else
    {printf("error closing model file!\r\n");}
}

/**
  * 函数功能：执行Model训练
  * 输入参数：
  * 返 回 值：
  * 相关变量：
  * 说    明：(1f)-> | ->(2f)
              (1b)<- | <-(2b)
  */
void nnExecuteModel(uint64_t Iter, curandGenerator_t cuGen, gsl_rng *gsGen)
{
    (void)cuGen;

    // 解析用户指定的物理显卡列表并校验有效性
    const int gpu_list[] = GPU_LIST;
    const int req_gpus = (int)(sizeof(gpu_list) / sizeof(gpu_list[0]));

    // 检测可用 GPU 数量
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    if (req_gpus < 1 || dev_count < 1)
    {
        fprintf(stderr, "No valid GPU configured or detected!\r\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < req_gpus; ++i)
    {
        if (gpu_list[i] < 0 || gpu_list[i] >= dev_count)
        {
            fprintf(stderr, "Invalid GPU ID %d in GPU_LIST (detected 0..%d)!\r\n",
                    gpu_list[i], dev_count - 1);
            exit(EXIT_FAILURE);
        }
    }
    int num_gpus = (req_gpus <= NUM_I) ? req_gpus : NUM_I;

    // 在进入多卡并行区前，由主线程读取一次 model.bin 到 Host 全局数组
    nnLoadModel();

    FILE *fp = fopen(OPUT_FILE, "w");
    if (fp == NULL) { printf("error opening output file!\r\n"); }

    // 预计算双段物理角频率网格与积分步长
    std::vector<double> omega_vec(N_FREQ);
    std::vector<double> pixel_vec(N_FREQ);
    const double px_low = (MID_omega-MIN_omega)/NUM_P;
    const double px_high = (MAX_omega-MID_omega)/NUM_P;
    for (int O = 0; O < N_FREQ; ++O)
    {
        if (O < NUM_P)
        {
            omega_vec[O] = MIN_omega + O*px_low;
            pixel_vec[O] = px_low;
        }
        else
        {
            omega_vec[O] = MID_omega + (O-NUM_P)*px_high;
            pixel_vec[O] = px_high;
        }
    }

    double kx[NUM_I][NUM_R-1] = {0};
    double mu[NUM_I][NUM_R] = {0};
    double zeta[NUM_I][NUM_R] = {0};
    std::vector<double> trans_pop(NUM_I*N_FREQ, 0.0);

    std::vector<int> gpu_final_iter(num_gpus, 0);
    std::vector<int> gpu_strict_cnt(num_gpus, 0);
    std::vector<int> gpu_plateau_cnt(num_gpus, 0);
    std::vector<int> gpu_unconv_cnt(num_gpus, 0);
    std::vector<double> gpu_final_Dx(num_gpus, 0.0);
    std::vector<double> gpu_final_Dr(num_gpus, 0.0);

    gaInitialGenerating(DNAlist, gsGen);

    /*=================== 开启多显卡 OpenMP 并行区 ==========================*/
    #pragma omp parallel num_threads(num_gpus)
    {
        int tid = omp_get_thread_num();
        int gpu_id = gpu_list[tid];

        // 划分当前显卡负责的个体区间 [id_start, id_start + total_L)
        int base_cnt = NUM_I / num_gpus;
        int rem_cnt = NUM_I % num_gpus;
        int id_start = tid * base_cnt + ((tid < rem_cnt) ? tid : rem_cnt);
        int total_L = base_cnt + ((tid < rem_cnt) ? 1 : 0);

        int alloc_L = (total_L < MAX_IND_PER_GPU) ? total_L : MAX_IND_PER_GPU;
        int alloc_sys = N_FREQ * alloc_L;
        int alloc_batch = alloc_sys * NUM_R;

        // 绑定物理显卡并打印型号信息
        CHECK_CUDA(cudaSetDevice(gpu_id));
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDeviceProperties(&prop, gpu_id));
        #pragma omp critical
        {
            printf("**Worker %d -> Using GPU %d: %s (individuals %d..%d, max_pass=%d)\r\n",
                   tid, gpu_id, prop.name, id_start, id_start + total_L - 1, alloc_L);
        }
        
        /*------------------ 初始化神经网络模型 -----------------------------*/
        // init cuBLAS/cuDNN
        cublasHandle_t cublasHandle;
        cudnnHandle_t cudnnHandle;
        curandGenerator_t devCuGen;
        CHECK_CUBLAS(cublasCreate(&cublasHandle));
        CHECK_CUDNN(cudnnCreate(&cudnnHandle));
        CHECK_CURAND(curandCreateGenerator(&devCuGen, CURAND_RNG_PSEUDO_DEFAULT));
        CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(devCuGen,
            (unsigned long long)time(NULL) + (unsigned long long)gpu_id));
        /*----------------- Forward Pass ------------------------------------*/
#define INIT_MEM(name) \
float *d_w##name, *d_b##name, *d_z##name, *d_h##name; \
CHECK_CUDA(cudaMalloc((void**)&d_w##name, \
    DNSE_ACTV_C*DNSE_ACTV_C*sizeof(float))); \
CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_w##name, \
    DNSE_ACTV_C*DNSE_ACTV_C, -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX)); \
CHECK_CUDA(cudaMalloc((void**)&d_b##name, DNSE_ACTV_C*sizeof(float))); \
CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_b##name, DNSE_ACTV_C, \
    -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX)); \
CHECK_CUDA(cudaMalloc((void**)&d_z##name, \
    (size_t)alloc_batch*DNSE_ACTV_C*sizeof(float))); \
CHECK_CUDA(cudaMalloc((void**)&d_h##name, \
    (size_t)alloc_batch*DNSE_ACTV_C*sizeof(float)))

#define INIT_TANH(name) \
cudnnTensorDescriptor_t z##name##Desc; \
CHECK_CUDNN(cudnnCreateTensorDescriptor(&z##name##Desc)); \
CHECK_CUDNN(cudnnSetTensor4dDescriptor(z##name##Desc, CUDNN_TENSOR_NCHW, \
    CUDNN_DATA_FLOAT, alloc_batch, DNSE_ACTV_C, 1, 1)); \
cudnnActivationDescriptor_t tanh##name##Desc; \
CHECK_CUDNN(cudnnCreateActivationDescriptor(&tanh##name##Desc)); \
CHECK_CUDNN(cudnnSetActivationDescriptor(tanh##name##Desc, \
    CUDNN_ACTIVATION_TANH, CUDNN_PROPAGATE_NAN, 0.0))

#define SET_TANH_BATCH(name, b_size) \
CHECK_CUDNN(cudnnSetTensor4dDescriptor(z##name##Desc, CUDNN_TENSOR_NCHW, \
    CUDNN_DATA_FLOAT, (b_size), DNSE_ACTV_C, 1, 1));

#define CPY_LOAD(name) \
CHECK_CUDA(cudaMemcpy(d_w##name, h_w##name, sizeof(h_w##name), \
    cudaMemcpyHostToDevice)); \
CHECK_CUDA(cudaMemcpy(d_b##name, h_b##name, sizeof(h_b##name), \
    cudaMemcpyHostToDevice))

        // layer1
        float *d_x, *d_w1, *d_b1, *d_z1, *d_h1;
        CHECK_CUDA(cudaMalloc((void**)&d_x,
            (size_t)alloc_batch*IPUT_DNSE_C*sizeof(float)));
        CHECK_CUDA(cudaMalloc((void**)&d_w1,
            DNSE_ACTV_C*IPUT_DNSE_C*sizeof(float)));
        CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_w1,
            DNSE_ACTV_C*IPUT_DNSE_C, -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
        CHECK_CUDA(cudaMalloc((void**)&d_b1, DNSE_ACTV_C*sizeof(float)));
        CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_b1, DNSE_ACTV_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
        CHECK_CUDA(cudaMalloc((void**)&d_z1,
            (size_t)alloc_batch*DNSE_ACTV_C*sizeof(float)));
        CHECK_CUDA(cudaMalloc((void**)&d_h1,
            (size_t)alloc_batch*DNSE_ACTV_C*sizeof(float)));

        const float alpha = 1.0f, beta = 0.0f; INIT_TANH(1);
        INIT_MEM(2); INIT_TANH(2); INIT_MEM(3); INIT_TANH(3);
        INIT_MEM(4); INIT_TANH(4); INIT_MEM(5); INIT_TANH(5);
        INIT_MEM(6); INIT_TANH(6); INIT_MEM(7); INIT_TANH(7);

        // layer8
        float *d_w8, *d_b8, *d_z8;
        CHECK_CUDA(cudaMalloc((void**)&d_w8,
            DNSE_OPUT_C*DNSE_ACTV_C*sizeof(float)));
        CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_w8,
            DNSE_OPUT_C*DNSE_ACTV_C, -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
        CHECK_CUDA(cudaMalloc((void**)&d_b8, DNSE_OPUT_C*sizeof(float)));
        CHECK_CURAND(curandGenerateUniformRange(devCuGen, d_b8, DNSE_OPUT_C,
            -INIT_WEIGHTS_MAX, INIT_WEIGHTS_MAX));
        CHECK_CUDA(cudaMalloc((void**)&d_z8,
            (size_t)alloc_batch*DNSE_OPUT_C*sizeof(float)));

        curandDestroyGenerator(devCuGen);

        CPY_LOAD(1);CPY_LOAD(2);CPY_LOAD(3);CPY_LOAD(4);
        CPY_LOAD(5);CPY_LOAD(6);CPY_LOAD(7);CPY_LOAD(8);

        /*----------------- 执行神经网络模型 --------------------------------*/
#define EXEC_DNSE(name, next) \
CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z##name, d_h##next, \
d_w##name, d_b##name, cur_batch, DNSE_ACTV_C, DNSE_ACTV_C));

#define EXEC_TANH(name) \
CHECK_CUDNN(cudnnActivationForward(cudnnHandle, tanh##name##Desc, &alpha, \
z##name##Desc, d_z##name, &beta, z##name##Desc, d_h##name));

        /*----------------- 分配当前显卡的 GPU 波场与单系统收敛状态数组 -----*/
        double *d_omega_vec = NULL;
        double *d_sub_mK_ratio = NULL, *d_sub_kx = NULL, *d_sub_mu = NULL,
            *d_sub_zeta = NULL;
        double *d_Omega = NULL, *d_mu = NULL, *d_zeta = NULL;
        double *d_phase_R = NULL, *d_phase_I = NULL;
        double *d_f1_R = NULL, *d_f1_I = NULL, *d_b1_R = NULL, *d_b1_I = NULL;
        double *d_f2_R = NULL, *d_f2_I = NULL, *d_b2_R = NULL, *d_b2_I = NULL;
        double *d_sys_rel_dx = NULL, *d_sys_rel_dr = NULL, *d_trans = NULL;
        float *d_sys_dx_ring = NULL;
        char *d_inv = NULL, *d_sys_done = NULL;
        _step_stats *d_stats = NULL;

        const size_t ring_elems =
            (size_t)((STAG_WINDOW > 0) ? STAG_WINDOW : 1)*alloc_sys;

        CHECK_CUDA(cudaMalloc((void**)&d_omega_vec, (size_t)N_FREQ*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sub_mK_ratio, (size_t)alloc_L*NUM_R*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sub_kx, (size_t)alloc_L*(NUM_R-1)*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sub_mu, (size_t)alloc_L*NUM_R*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sub_zeta, (size_t)alloc_L*NUM_R*sizeof(double)));

        CHECK_CUDA(cudaMalloc((void**)&d_Omega, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_mu, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_zeta, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_phase_R, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_phase_I, (size_t)alloc_batch*sizeof(double)));

        CHECK_CUDA(cudaMalloc((void**)&d_f1_R, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_f1_I, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_b1_R, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_b1_I, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_f2_R, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_f2_I, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_b2_R, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_b2_I, (size_t)alloc_batch*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_inv,  (size_t)alloc_batch*sizeof(char)));

        CHECK_CUDA(cudaMalloc((void**)&d_sys_done, (size_t)alloc_sys*sizeof(char)));
        CHECK_CUDA(cudaMalloc((void**)&d_sys_rel_dx, (size_t)alloc_sys*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sys_rel_dr, (size_t)alloc_sys*sizeof(double)));
        CHECK_CUDA(cudaMalloc((void**)&d_sys_dx_ring, ring_elems*sizeof(float)));
        CHECK_CUDA(cudaMalloc((void**)&d_stats, sizeof(_step_stats)));
        CHECK_CUDA(cudaMalloc((void**)&d_trans, (size_t)alloc_sys*sizeof(double)));

        // 将物理频率网格一次性上传到当前显卡
        CHECK_CUDA(cudaMemcpy(d_omega_vec, omega_vec.data(),
            (size_t)N_FREQ*sizeof(double), cudaMemcpyHostToDevice));

        std::vector<double> h_sub_mK_ratio(alloc_L*NUM_R);
        std::vector<double> h_sub_trans(alloc_sys);

        /*----------------- 逐代进化与全 GPU 单系统独立收敛迭代 -------------*/
        for (uint64_t E = 0; E < Iter; ++E)
        {
            #pragma omp single
            {
                if (E != 0)
                {
                    gaCrossover(DNAlist, fitnessTag, incidenceList, gsGen);
                    gaMutate(DNAlist, fitnessTag, gsGen);
                }
                gaSetDNAdata(DNAlist, kx, mu, zeta);
            }

            int dev_worst_iter = 0;
            int dev_strict_cnt = 0;
            int dev_plateau_cnt = 0;
            int dev_unconv_cnt = 0;
            double dev_worst_Dx = 0.0, dev_worst_Dr = 0.0;

            // 子批次循环（按 MAX_IND_PER_GPU 分趟执行）
            for (int sub_off = 0; sub_off < total_L; sub_off += MAX_IND_PER_GPU)
            {
                int sub_start = id_start + sub_off;
                int cur_L = std::min((int)MAX_IND_PER_GPU, total_L-sub_off);
                int num_sys = N_FREQ*cur_L;
                int cur_batch = num_sys * NUM_R;

                SET_TANH_BATCH(1, cur_batch); SET_TANH_BATCH(2, cur_batch);
                SET_TANH_BATCH(3, cur_batch); SET_TANH_BATCH(4, cur_batch);
                SET_TANH_BATCH(5, cur_batch); SET_TANH_BATCH(6, cur_batch);
                SET_TANH_BATCH(7, cur_batch);

                for (int L = 0; L < cur_L; ++L)
                {
                    int Id = sub_start + L;
                    for (int R = 0; R < NUM_R; ++R)
                    {
                        double m_val = (double)DNAlist[Id][R+NUM_R-1];
                        double K_val = (double)DNAlist[Id][R+2*NUM_R-1];
                        h_sub_mK_ratio[L*NUM_R+R] = std::sqrt(m_val/K_val);
                    }
                }

                CHECK_CUDA(cudaMemcpy(d_sub_mK_ratio, h_sub_mK_ratio.data(),
                    (size_t)cur_L*NUM_R*sizeof(double), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_sub_kx, kx[sub_start],
                    (size_t)cur_L*(NUM_R-1)*sizeof(double), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_sub_mu, mu[sub_start],
                    (size_t)cur_L*NUM_R*sizeof(double), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_sub_zeta, zeta[sub_start],
                    (size_t)cur_L*NUM_R*sizeof(double), cudaMemcpyHostToDevice));

                int grid_sys  = (num_sys+255)/256;
                int grid_cell = (cur_batch+255)/256;

                kernelInitSubBatch<<<grid_sys, 256>>>(d_omega_vec,
                    d_sub_mK_ratio, d_sub_kx, d_sub_mu, d_sub_zeta, d_Omega,
                    d_mu, d_zeta, d_phase_R, d_phase_I, d_f1_R, d_f1_I, d_b1_R,
                    d_b1_I, d_f2_R, d_f2_I, d_b2_R, d_b2_I, d_sys_done,
                    d_sys_rel_dx, d_sys_rel_dr, cur_L, num_sys);
                CHECK_CUDA(cudaGetLastError());

#if (STAG_WINDOW > 0)
                CHECK_CUDA(cudaMemset(d_sys_dx_ring, 0,
                    (size_t)STAG_WINDOW*num_sys*sizeof(float)));
#endif

                _step_stats h_stats = {0.0, 0.0, num_sys, 0, 0, 0};
                CHECK_CUDA(cudaMemcpy(d_stats, &h_stats,
                    sizeof(_step_stats), cudaMemcpyHostToDevice));

                int final_iter = 0;
                double final_Dx = 0.0, final_Dr = 0.0;

                // GPU 全并行固定点迭代：跳过已冻结输入 -> 经典 8 层前向传播 -> 单系统独立双层收敛判定
                for (int iter = 0; iter < ITER_TRANS_MAX; ++iter)
                {
                    kernelBuildInput<<<grid_cell, 256>>>(d_x, d_inv, d_sys_done,
                        d_f1_R, d_f1_I, d_b2_R, d_b2_I, d_Omega, d_mu, d_zeta,
                        cur_batch);

                    // 经典 8 层全并行前向传播
                    CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z1, d_x,
                        d_w1, d_b1, cur_batch, DNSE_ACTV_C, IPUT_DNSE_C));
                    EXEC_TANH(1);
                    EXEC_DNSE(2, 1); EXEC_TANH(2);
                    EXEC_DNSE(3, 2); EXEC_TANH(3);
                    EXEC_DNSE(4, 3); EXEC_TANH(4);
                    EXEC_DNSE(5, 4); EXEC_TANH(5);
                    EXEC_DNSE(6, 5); EXEC_TANH(6);
                    EXEC_DNSE(7, 6); EXEC_TANH(7);
                    CHECK_CUBLAS(cublasDenseForward(cublasHandle, d_z8, d_h7,
                        d_w8, d_b8, cur_batch, DNSE_OPUT_C, DNSE_ACTV_C));

                    // 仅清零 d_stats 前两个 double (max_Dx, max_Dr)，保留累计收敛计数
                    CHECK_CUDA(cudaMemset(d_stats, 0, 2 * sizeof(double)));
                    kernelRecoverAndUpdate<<<grid_sys, 256>>>(d_z8, d_inv,
                        d_sys_done, d_Omega, d_mu, d_zeta, d_phase_R, d_phase_I,
                        d_f1_R, d_f1_I, d_b1_R, d_b1_I, d_f2_R, d_f2_I, d_b2_R,
                        d_b2_I, d_sys_rel_dx, d_sys_rel_dr, d_sys_dx_ring,
                        d_stats, iter, num_sys);

                    // 拷贝 32 字节统计结构体，当全部独立系统均已冻结收敛 (active_count == 0) 时立即停止
                    CHECK_CUDA(cudaMemcpy(&h_stats, d_stats,
                        sizeof(_step_stats), cudaMemcpyDeviceToHost));

                    final_iter = iter + 1;
                    final_Dx = h_stats.max_Dx;
                    final_Dr = h_stats.max_Dr;
                    if (h_stats.active_count == 0) {break;}
                }

                dev_strict_cnt  += h_stats.strict_count;
                dev_plateau_cnt += h_stats.plateau_count;
                dev_unconv_cnt  += h_stats.active_count;
                if (final_iter > dev_worst_iter) {dev_worst_iter = final_iter;}
                if (final_Dx > dev_worst_Dx) {dev_worst_Dx = final_Dx;}
                if (final_Dr > dev_worst_Dr) {dev_worst_Dr = final_Dr;}

                // 提取当前子批次透射率谱并拷回积分最大连续带隙面积
                kernelExtractTrans<<<grid_sys, 256>>>(d_f1_R, d_f1_I, d_f2_R,
                    d_f2_I, d_trans, num_sys);
                CHECK_CUDA(cudaMemcpy(h_sub_trans.data(), d_trans,
                    (size_t)num_sys*sizeof(double), cudaMemcpyDeviceToHost));

                for (int L = 0; L < cur_L; ++L)
                {
                    int Id = sub_start + L;
                    int bandGap = 0;
                    double S_back = 0.0;
                    double best_S = 0.0;

                    for (int O = 0; O < N_FREQ; ++O)
                    {
                        double T_val = h_sub_trans[O*cur_L+L];
                        trans_pop[Id*N_FREQ+O] = T_val;

                        if (T_val < THR_TRANSRAT)
                        {
                            bandGap = 1;
                            S_back += (THR_TRANSRAT-T_val)*pixel_vec[O];
                        }
                        if (bandGap == 1 && (T_val >= THR_TRANSRAT || O == N_FREQ-1))
                        {
                            bandGap = 0;
                            if (S_back > best_S) {best_S = S_back;}
                            S_back = 0.0;
                        }
                    }
                    DNAlist[Id][NUM_DNA-1] = (float)best_S;
                }
            }

            gpu_final_iter[tid] = dev_worst_iter;
            gpu_strict_cnt[tid] = dev_strict_cnt;
            gpu_plateau_cnt[tid] = dev_plateau_cnt;
            gpu_unconv_cnt[tid] = dev_unconv_cnt;
            gpu_final_Dx[tid] = dev_worst_Dx;
            gpu_final_Dr[tid] = dev_worst_Dr;

            #pragma omp barrier

            #pragma omp single
            {
                int worst_iter = 0;
                int total_strict = 0;
                int total_plateau = 0;
                int total_unconv = 0;
                double worst_Dx = 0.0, worst_Dr = 0.0;
                for (int g = 0; g < num_gpus; ++g)
                {
                    total_strict += gpu_strict_cnt[g];
                    total_plateau += gpu_plateau_cnt[g];
                    total_unconv += gpu_unconv_cnt[g];
                    if (gpu_final_iter[g] > worst_iter)
                    {worst_iter = gpu_final_iter[g];}
                    if (gpu_final_Dx[g] > worst_Dx)
                    {worst_Dx = gpu_final_Dx[g];}
                    if (gpu_final_Dr[g] > worst_Dr)
                    {worst_Dr = gpu_final_Dr[g];}
                }

                gaArrangeFitness(DNAlist, fitnessTag, incidenceList);
                printf("[Epoch %3lu/%3lu | iter=%4d | Strict:%d Plateau:%d Unconv:%d | Dx=%.2e Dr=%.2e] \r\n",
                    (unsigned long)(E + 1), (unsigned long)Iter,
                    worst_iter, total_strict, total_plateau, total_unconv,
                    worst_Dx, worst_Dr);
                gaPrintEvoResult(fitnessTag);
                if (fp != NULL)
                {gaFilePrintEvoResult(fp, (int)E, DNAlist, fitnessTag);}
            }
        }

        /*------------------ 解除神经网络与波场显存 -------------------------*/
#define FREE_MEM(name) \
cudnnDestroyActivationDescriptor(tanh##name##Desc); \
cudnnDestroyTensorDescriptor(z##name##Desc); \
cudaFree(d_w##name); cudaFree(d_b##name); \
cudaFree(d_z##name); cudaFree(d_h##name);

        cudnnDestroy(cudnnHandle);
        cublasDestroy(cublasHandle);

        cudaFree(d_omega_vec);
        cudaFree(d_sub_mK_ratio); cudaFree(d_sub_kx); cudaFree(d_sub_mu);
        cudaFree(d_sub_zeta);
        cudaFree(d_Omega); cudaFree(d_mu); cudaFree(d_zeta);
        cudaFree(d_phase_R); cudaFree(d_phase_I);
        cudaFree(d_f1_R); cudaFree(d_f1_I); cudaFree(d_b1_R); cudaFree(d_b1_I);
        cudaFree(d_f2_R); cudaFree(d_f2_I); cudaFree(d_b2_R); cudaFree(d_b2_I);
        cudaFree(d_inv);
        cudaFree(d_sys_done); cudaFree(d_sys_rel_dx); cudaFree(d_sys_rel_dr);
        cudaFree(d_sys_dx_ring); cudaFree(d_stats); cudaFree(d_trans);

        cudaFree(d_x);
        FREE_MEM(1); FREE_MEM(2); FREE_MEM(3); FREE_MEM(4);
        FREE_MEM(5); FREE_MEM(6); FREE_MEM(7);
        cudaFree(d_w8); cudaFree(d_b8); cudaFree(d_z8);
    }

    //gaPrintBestIndividual(DNAlist, fitnessTag);

    if (fp != NULL)
    {
        if (fclose(fp) == 0) {printf("output file has been closed~\r\n");}
        else {printf("error closing output file!\r\n");}
    }
}

/* user code end 3*/

/* end of file --------------------------------------------------------------*/




