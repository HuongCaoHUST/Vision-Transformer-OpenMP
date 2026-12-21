#include "cuda_vit.h"

#include <cuda_runtime.h>

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cls_token.h"
#include "layer_norm.h"
#include "mlp.h"
#include "multi_head_attention.h"
#include "patch_embedding.h"
#include "position_embedding.h"
#include "transformer_encoder.h"

#define MAX_BLOCKS 16

/*
 * CIFAR-10 ViT backend.  The image geometry (32x32x3, patch 8x8 -> 16 patches)
 * and the number of classes (10) are fixed.  The model capacity (embedding
 * dimension, number of heads, head dimension, MLP hidden dimension) is read
 * from the source model at runtime and passed to the kernels through
 * __constant__ memory, so the tiny/small/base configs all work.
 */
#define IMG_H 32
#define IMG_W 32
#define CH 3
#define PATCH 8
#define PR 4
#define PC 4
#define NUM_PATCHES 16
#define PATCH_DIM 192
#define SEQ 17
#define NUM_CLASSES 10

/* Runtime model-capacity dimensions, set once in cuda_vit_create. */
__constant__ int c_EMBED_D;
__constant__ int c_HEADS;
__constant__ int c_HEAD_DIM;

#define GELU_C 0.7978845608f
#define GELU_CC 0.044715f
#define CUDA_THREADS 256

static __device__ __forceinline__ float gelu_f_dev(float x)
{
    float inner = GELU_C * (x + GELU_CC * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ float gelu_df_dev(float x)
{
    float inner = GELU_C * (x + GELU_CC * x * x * x);
    float t = tanhf(inner);
    float inner_d = GELU_C * (1.0f + 3.0f * GELU_CC * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * inner_d;
}

/* ============================ patch embedding ============================ */

__global__ void patch_fwd_k(const float *img, const float *W, const float *bias,
                            float *out, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * NUM_PATCHES * c_EMBED_D;
    if (idx >= total) {
        return;
    }

    int b = idx / (NUM_PATCHES * c_EMBED_D);
    int rem = idx % (NUM_PATCHES * c_EMBED_D);
    int p = rem / c_EMBED_D;
    int e = rem % c_EMBED_D;

    float value = bias[e];
    for (int k = 0; k < PATCH_DIM; ++k) {
        int r = k / (PATCH * CH);
        int rrem = k % (PATCH * CH);
        int c = rrem / CH;
        int ch = rrem % CH;
        int pr = p / PC;
        int pc = p % PC;
        int ir = pr * PATCH + r;
        int ic = pc * PATCH + c;
        int pixel = (ir * IMG_W + ic) * CH + ch;
        value += img[b * (IMG_H * IMG_W * CH) + pixel] * W[k * c_EMBED_D + e];
    }
    out[(b * NUM_PATCHES + p) * c_EMBED_D + e] = value;
}

__global__ void patch_bwd_k(const float *img, const float *dY, float *dW, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= PATCH_DIM * c_EMBED_D) {
        return;
    }
    int k = idx / c_EMBED_D;
    int e = idx % c_EMBED_D;
    int r = k / (PATCH * CH);
    int rrem = k % (PATCH * CH);
    int c = rrem / CH;
    int ch = rrem % CH;

    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        for (int p = 0; p < NUM_PATCHES; ++p) {
            int pr = p / PC;
            int pc = p % PC;
            int ir = pr * PATCH + r;
            int ic = pc * PATCH + c;
            int pixel = (ir * IMG_W + ic) * CH + ch;
            acc += img[b * (IMG_H * IMG_W * CH) + pixel]
                   * dY[(b * NUM_PATCHES + p) * c_EMBED_D + e];
        }
    }
    dW[k * c_EMBED_D + e] += acc;
}

/* ==================== CLS token + positional embedding =================== */

__global__ void cls_pos_fwd_k(const float *patches, const float *cls,
                              const float *pos, float *out, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * SEQ * c_EMBED_D;
    if (idx >= total) {
        return;
    }
    int b = idx / (SEQ * c_EMBED_D);
    int rem = idx % (SEQ * c_EMBED_D);
    int t = rem / c_EMBED_D;
    int e = rem % c_EMBED_D;

    float v;
    if (t == 0) {
        v = cls[e];
    } else {
        v = patches[(b * NUM_PATCHES + (t - 1)) * c_EMBED_D + e];
    }
    out[(b * SEQ + t) * c_EMBED_D + e] = v + pos[t * c_EMBED_D + e];
}

__global__ void cls_pos_bwd_grad_k(const float *dY, float *dcls,
                                   float *dpos, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SEQ * c_EMBED_D) {
        return;
    }
    int t = idx / c_EMBED_D;
    int e = idx % c_EMBED_D;

    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        acc += dY[(b * SEQ + t) * c_EMBED_D + e];
    }
    if (t == 0) {
        dcls[e] += acc;
    }
    dpos[t * c_EMBED_D + e] += acc;
}

__global__ void cls_pos_bwd_patch_k(const float *dY, float *dpatches, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * NUM_PATCHES * c_EMBED_D;
    if (idx >= total) {
        return;
    }
    int b = idx / (NUM_PATCHES * c_EMBED_D);
    int rem = idx % (NUM_PATCHES * c_EMBED_D);
    int t = rem / c_EMBED_D;
    int e = rem % c_EMBED_D;
    dpatches[(b * NUM_PATCHES + t) * c_EMBED_D + e] =
        dY[(b * SEQ + (t + 1)) * c_EMBED_D + e];
}

/* ============================ generic GEMM =============================== */

__global__ void gemm_bias_k(const float *X, const float *W, const float *bias,
                            float *Y, int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) {
        return;
    }
    int m = idx / N;
    int n = idx % N;
    float acc = bias[n];
    for (int k = 0; k < K; ++k) {
        acc += X[m * K + k] * W[k * N + n];
    }
    Y[m * N + n] = acc;
}

__global__ void gemm_bwd_dx_k(const float *dY, const float *W, float *dX,
                              int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) {
        return;
    }
    int m = idx / K;
    int k = idx % K;
    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        acc += dY[m * N + n] * W[k * N + n];
    }
    dX[m * K + k] += acc;
}

__global__ void gemm_bwd_dw_k(const float *X, const float *dY, float *dW,
                              int M, int N, int K)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= K * N) {
        return;
    }
    int k = idx / N;
    int n = idx % N;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        acc += X[m * K + k] * dY[m * N + n];
    }
    dW[k * N + n] += acc;
}

__global__ void colsum_k(const float *M_, float *out, int rows, int cols)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= cols) {
        return;
    }
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += M_[r * cols + n];
    }
    out[n] += acc;
}

__global__ void colsum_mul_k(const float *X, const float *Y, float *out,
                             int rows, int cols)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= cols) {
        return;
    }
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += X[r * cols + n] * Y[r * cols + n];
    }
    out[n] += acc;
}

/* ============================ activations ================================ */

__global__ void gelu_fwd_k(const float *in, float *out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    out[i] = gelu_f_dev(in[i]);
}

__global__ void gelu_bwd_k(const float *out_grad, const float *in,
                           float *in_grad, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    in_grad[i] = out_grad[i] * gelu_df_dev(in[i]);
}

/* ============================ layer norm ================================= */

__global__ void ln_fwd_k(const float *in, const float *gamma, const float *beta,
                         float *out, float *norm, int rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }

    float mean = 0.0f;
    for (int c = 0; c < c_EMBED_D; ++c) {
        mean += in[r * c_EMBED_D + c];
    }
    mean /= (float)c_EMBED_D;

    float var = 0.0f;
    for (int c = 0; c < c_EMBED_D; ++c) {
        float d = in[r * c_EMBED_D + c] - mean;
        var += d * d;
    }
    var /= (float)c_EMBED_D;

    float inv = 1.0f / sqrtf(var + 1e-5f);
    for (int c = 0; c < c_EMBED_D; ++c) {
        float xh = (in[r * c_EMBED_D + c] - mean) * inv;
        norm[r * c_EMBED_D + c] = xh;
        out[r * c_EMBED_D + c] = gamma[c] * xh + beta[c];
    }
}

__global__ void ln_bwd_k(const float *in, const float *dy, const float *gamma,
                         float *dx, float *norm, int rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }

    float mean = 0.0f;
    for (int c = 0; c < c_EMBED_D; ++c) {
        mean += in[r * c_EMBED_D + c];
    }
    mean /= (float)c_EMBED_D;

    float var = 0.0f;
    for (int c = 0; c < c_EMBED_D; ++c) {
        float d = in[r * c_EMBED_D + c] - mean;
        var += d * d;
    }
    var /= (float)c_EMBED_D;

    float inv = 1.0f / sqrtf(var + 1e-5f);

    float sum_sg = 0.0f;
    float sum_sgn = 0.0f;
    for (int c = 0; c < c_EMBED_D; ++c) {
        float xh = (in[r * c_EMBED_D + c] - mean) * inv;
        float sg = gamma[c] * dy[r * c_EMBED_D + c];
        norm[r * c_EMBED_D + c] = xh;
        sum_sg += sg;
        sum_sgn += sg * xh;
    }

    float D = (float)c_EMBED_D;
    for (int c = 0; c < c_EMBED_D; ++c) {
        float xh = (in[r * c_EMBED_D + c] - mean) * inv;
        float sg = gamma[c] * dy[r * c_EMBED_D + c];
        dx[r * c_EMBED_D + c] = inv * (sg * D - sum_sg - xh * sum_sgn) / D;
    }
}

/* ============================ attention ================================== */

__global__ void attn_fwd_k(const float *Q, const float *K, const float *V,
                           float *P, float *context, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * c_HEADS * SEQ) {
        return;
    }
    int b = idx / (c_HEADS * SEQ);
    int r = idx % (c_HEADS * SEQ);
    int h = r / SEQ;
    int q = r % SEQ;

    float scale = 1.0f / sqrtf((float)c_HEAD_DIM);
    float scores[SEQ];
    float maxv = -FLT_MAX;

    for (int k = 0; k < SEQ; ++k) {
        float s = 0.0f;
        for (int d = 0; d < c_HEAD_DIM; ++d) {
            s += Q[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d]
                 * K[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d];
        }
        s *= scale;
        scores[k] = s;
        maxv = fmaxf(maxv, s);
    }

    float sum = 0.0f;
    for (int k = 0; k < SEQ; ++k) {
        float e = expf(scores[k] - maxv);
        scores[k] = e;
        sum += e;
    }

    for (int k = 0; k < SEQ; ++k) {
        P[((b * c_HEADS + h) * SEQ + q) * SEQ + k] = scores[k] / sum;
    }
    for (int d = 0; d < c_HEAD_DIM; ++d) {
        float c = 0.0f;
        for (int k = 0; k < SEQ; ++k) {
            c += (scores[k] / sum)
                 * V[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d];
        }
        context[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d] = c;
    }
}

__global__ void attn_bwd_scores_k(const float *dcontext, const float *V,
                                  const float *P, float *score_grad, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * c_HEADS * SEQ) {
        return;
    }
    int b = idx / (c_HEADS * SEQ);
    int r = idx % (c_HEADS * SEQ);
    int h = r / SEQ;
    int q = r % SEQ;

    float scale = 1.0f / sqrtf((float)c_HEAD_DIM);
    float cdot[SEQ];
    float attn_dot = 0.0f;

    for (int k = 0; k < SEQ; ++k) {
        float c = 0.0f;
        for (int d = 0; d < c_HEAD_DIM; ++d) {
            c += dcontext[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d]
                 * V[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d];
        }
        cdot[k] = c;
        attn_dot += P[((b * c_HEADS + h) * SEQ + q) * SEQ + k] * c;
    }

    for (int k = 0; k < SEQ; ++k) {
        float p = P[((b * c_HEADS + h) * SEQ + q) * SEQ + k];
        score_grad[((b * c_HEADS + h) * SEQ + q) * SEQ + k] =
            p * (cdot[k] - attn_dot) * scale;
    }
}

__global__ void attn_bwd_dv_k(const float *P, const float *dcontext, float *dV,
                              int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_head = SEQ * c_HEAD_DIM;
    if (idx >= batch * c_HEADS * per_head) {
        return;
    }
    int bh = idx / per_head;
    int rem = idx % per_head;
    int k = rem / c_HEAD_DIM;
    int d = rem % c_HEAD_DIM;
    int b = bh / c_HEADS;
    int h = bh % c_HEADS;

    float acc = 0.0f;
    for (int q = 0; q < SEQ; ++q) {
        acc += P[((b * c_HEADS + h) * SEQ + q) * SEQ + k]
               * dcontext[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d];
    }
    dV[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d] = acc;
}

__global__ void attn_bwd_dq_k(const float *score_grad, const float *K, float *dQ,
                              int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_head = SEQ * c_HEAD_DIM;
    if (idx >= batch * c_HEADS * per_head) {
        return;
    }
    int bh = idx / per_head;
    int rem = idx % per_head;
    int q = rem / c_HEAD_DIM;
    int d = rem % c_HEAD_DIM;
    int b = bh / c_HEADS;
    int h = bh % c_HEADS;

    float acc = 0.0f;
    for (int k = 0; k < SEQ; ++k) {
        acc += score_grad[((b * c_HEADS + h) * SEQ + q) * SEQ + k]
               * K[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d];
    }
    dQ[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d] = acc;
}

__global__ void attn_bwd_dk_k(const float *score_grad, const float *Q, float *dK,
                              int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int per_head = SEQ * c_HEAD_DIM;
    if (idx >= batch * c_HEADS * per_head) {
        return;
    }
    int bh = idx / per_head;
    int rem = idx % per_head;
    int k = rem / c_HEAD_DIM;
    int d = rem % c_HEAD_DIM;
    int b = bh / c_HEADS;
    int h = bh % c_HEADS;

    float acc = 0.0f;
    for (int q = 0; q < SEQ; ++q) {
        acc += score_grad[((b * c_HEADS + h) * SEQ + q) * SEQ + k]
               * Q[(b * SEQ + q) * c_EMBED_D + h * c_HEAD_DIM + d];
    }
    dK[(b * SEQ + k) * c_EMBED_D + h * c_HEAD_DIM + d] = acc;
}

/* ============================ classifier ================================= */

__global__ void gather_cls_k(const float *tokens, float *feature, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * c_EMBED_D) {
        return;
    }
    int b = idx / c_EMBED_D;
    int e = idx % c_EMBED_D;
    feature[b * c_EMBED_D + e] = tokens[(b * SEQ) * c_EMBED_D + e];
}

__global__ void scatter_cls_k(const float *dfeature, float *dtokens, int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * c_EMBED_D) {
        return;
    }
    int b = idx / c_EMBED_D;
    int e = idx % c_EMBED_D;
    dtokens[(b * SEQ) * c_EMBED_D + e] = dfeature[b * c_EMBED_D + e];
}

/* ============================ loss ======================================= */

__global__ void softmax_ce_k(const float *logits, const int *labels,
                             float *dlogits, float *sample_loss, int batch)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) {
        return;
    }

    float maxv = -FLT_MAX;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        maxv = fmaxf(maxv, logits[b * NUM_CLASSES + c]);
    }
    float sum = 0.0f;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        sum += expf(logits[b * NUM_CLASSES + c] - maxv);
    }
    int target = labels[b];
    float loss = logf(sum) + maxv - logits[b * NUM_CLASSES + target];
    sample_loss[b] = loss;

    float inv = 1.0f / (float)batch;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float p = expf(logits[b * NUM_CLASSES + c] - maxv) / sum;
        dlogits[b * NUM_CLASSES + c] = (p - (c == target ? 1.0f : 0.0f)) * inv;
    }
}

/* ============================ update ===================================== */

__global__ void sgd_update_k(float *param, const float *grad, float *velocity,
                             float lr, float momentum, float weight_decay, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    velocity[i] = momentum * velocity[i] + grad[i] + weight_decay * param[i];
    param[i] -= lr * velocity[i];
}

__global__ void add_k(const float *a, const float *b, float *out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    out[i] = a[i] + b[i];
}

__global__ void add_inplace_k(float *a, const float *b, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    a[i] += b[i];
}

__global__ void zero_k(float *a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    a[i] = 0.0f;
}

/* ============================ host side ================================== */

typedef struct {
    int D;
    int H;
    int C;
    int L;
    int P;
    int S;
    int PD;
    int heads;
    int hdim;
    int img_h, img_w, ch, patch, pr, pc;
} CudaCfg;

typedef struct {
    size_t patch_w, patch_b, cls, pos;
    size_t class_w, class_b;
    size_t ln1_g[MAX_BLOCKS], ln1_b[MAX_BLOCKS];
    size_t wq[MAX_BLOCKS], wk[MAX_BLOCKS], wv[MAX_BLOCKS], wo[MAX_BLOCKS];
    size_t bq[MAX_BLOCKS], bk[MAX_BLOCKS], bv[MAX_BLOCKS], bo[MAX_BLOCKS];
    size_t ln2_g[MAX_BLOCKS], ln2_b[MAX_BLOCKS];
    size_t wi[MAX_BLOCKS], bi[MAX_BLOCKS], wo2[MAX_BLOCKS], bo2[MAX_BLOCKS];
    size_t total;
} CudaLayout;

typedef struct {
    float *ln1g, *ln1b, *wq, *wk, *wv, *wo, *bq, *bk, *bv, *bo;
    float *ln2g, *ln2b, *wi, *bi, *wo2, *bo2;
} BlockPtrs;

struct CudaVit {
    CudaCfg cfg;
    CudaLayout layout;
    int batch;
    char error[256];
    float momentum;
    float weight_decay;

    float *params;
    float *grads;
    float *velocity;

    float *PW, *PB, *CLS, *POS, *CW, *CB;
    float *GPW, *GPB, *GCLS, *GPOS, *GCW, *GCB;
    BlockPtrs P[MAX_BLOCKS];
    BlockPtrs G[MAX_BLOCKS];

    float *img;
    int *labels;
    float *logits, *sample_loss, *dlogits;
    float *patches, *dpatches, *final_tokens, *feature, *dfeature;
    float *block_input[MAX_BLOCKS], *ln1[MAX_BLOCKS], *prob[MAX_BLOCKS];
    float *res1[MAX_BLOCKS], *ln2[MAX_BLOCKS], *hidden[MAX_BLOCKS];
    float *hidden_act[MAX_BLOCKS];
    float *Q, *K, *V, *context, *prob_scratch, *score_grad;
    float *dQ, *dK, *dV, *dcontext;
    float *attn_out, *mlp_out, *dres1, *dln1, *dln2, *dhlin, *dh;
    float *norm, *dout, *din;
};

static int cuda_fail(CudaVit *cuda, const char *what, cudaError_t err)
{
    if (err != cudaSuccess) {
        snprintf(cuda->error, sizeof(cuda->error), "%s: %s", what,
                 cudaGetErrorString(err));
    } else {
        snprintf(cuda->error, sizeof(cuda->error), "%s", what);
    }
    fprintf(stderr, "[cuda_vit] %s\n", cuda->error);
    return -1;
}

static int check_launch(CudaVit *cuda, const char *what)
{
    cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : cuda_fail(cuda, what, err);
}

static void build_layout(CudaVit *cuda)
{
    CudaCfg *c = &cuda->cfg;
    CudaLayout *lo = &cuda->layout;
    size_t cur = 0;
    int i;

    memset(lo, 0, sizeof(*lo));

    lo->patch_w = cur; cur += (size_t)c->PD * c->D;
    lo->patch_b = cur; cur += (size_t)c->D;
    lo->cls = cur; cur += (size_t)c->D;
    lo->pos = cur; cur += (size_t)c->S * c->D;

    for (i = 0; i < c->L; ++i) {
        lo->ln1_g[i] = cur; cur += (size_t)c->D;
        lo->ln1_b[i] = cur; cur += (size_t)c->D;
        lo->wq[i] = cur; cur += (size_t)c->D * c->D;
        lo->wk[i] = cur; cur += (size_t)c->D * c->D;
        lo->wv[i] = cur; cur += (size_t)c->D * c->D;
        lo->wo[i] = cur; cur += (size_t)c->D * c->D;
        lo->bq[i] = cur; cur += (size_t)c->D;
        lo->bk[i] = cur; cur += (size_t)c->D;
        lo->bv[i] = cur; cur += (size_t)c->D;
        lo->bo[i] = cur; cur += (size_t)c->D;
        lo->ln2_g[i] = cur; cur += (size_t)c->D;
        lo->ln2_b[i] = cur; cur += (size_t)c->D;
        lo->wi[i] = cur; cur += (size_t)c->D * c->H;
        lo->bi[i] = cur; cur += (size_t)c->H;
        lo->wo2[i] = cur; cur += (size_t)c->H * c->D;
        lo->bo2[i] = cur; cur += (size_t)c->D;
    }

    lo->class_w = cur; cur += (size_t)c->D * c->C;
    lo->class_b = cur; cur += (size_t)c->C;
    lo->total = cur;
}

static void pack_params(const VisionTransformer *model, const CudaCfg *c,
                        const CudaLayout *lo, float *host)
{
    PatchEmbedding *pe = vision_transformer_patch_embedding_mut((VisionTransformer *)model);
    int l;

    memcpy(host + lo->patch_w, patch_embedding_weights_mut(pe),
           sizeof(float) * (size_t)c->PD * c->D);
    memcpy(host + lo->patch_b, patch_embedding_bias_mut(pe),
           sizeof(float) * (size_t)c->D);
    memcpy(host + lo->cls,
           vision_transformer_cls_token_data_mut((VisionTransformer *)model),
           sizeof(float) * (size_t)c->D);
    memcpy(host + lo->pos,
           vision_transformer_position_embedding_data_mut((VisionTransformer *)model),
           sizeof(float) * (size_t)c->S * c->D);

    for (l = 0; l < c->L; ++l) {
        TransformerEncoder *block =
            vision_transformer_encoder_block_mut((VisionTransformer *)model, (size_t)l);
        LayerNorm *ln1 = transformer_encoder_attention_norm_mut(block);
        LayerNorm *ln2 = transformer_encoder_mlp_norm_mut(block);
        MultiHeadAttention *mha = transformer_encoder_attention_mut(block);
        MlpBlock *mlp = transformer_encoder_mlp_mut(block);

        memcpy(host + lo->ln1_g[l], layer_norm_gamma_mut(ln1),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->ln1_b[l], layer_norm_beta_mut(ln1),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->wq[l], multi_head_attention_query_weights_mut(mha),
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(host + lo->wk[l], multi_head_attention_key_weights_mut(mha),
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(host + lo->wv[l], multi_head_attention_value_weights_mut(mha),
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(host + lo->wo[l], multi_head_attention_output_weights_mut(mha),
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(host + lo->bq[l], multi_head_attention_query_bias_mut(mha),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->bk[l], multi_head_attention_key_bias_mut(mha),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->bv[l], multi_head_attention_value_bias_mut(mha),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->bo[l], multi_head_attention_output_bias_mut(mha),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->ln2_g[l], layer_norm_gamma_mut(ln2),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->ln2_b[l], layer_norm_beta_mut(ln2),
               sizeof(float) * (size_t)c->D);
        memcpy(host + lo->wi[l], mlp_input_weights_mut(mlp),
               sizeof(float) * (size_t)c->D * c->H);
        memcpy(host + lo->bi[l], mlp_input_bias_mut(mlp),
               sizeof(float) * (size_t)c->H);
        memcpy(host + lo->wo2[l], mlp_output_weights_mut(mlp),
               sizeof(float) * (size_t)c->H * c->D);
        memcpy(host + lo->bo2[l], mlp_output_bias_mut(mlp),
               sizeof(float) * (size_t)c->D);
    }

    memcpy(host + lo->class_w,
           vision_transformer_classifier_weight_mut((VisionTransformer *)model),
           sizeof(float) * (size_t)c->D * c->C);
    memcpy(host + lo->class_b,
           vision_transformer_classifier_bias_mut((VisionTransformer *)model),
           sizeof(float) * (size_t)c->C);
}

static void unpack_params(const float *host, const CudaCfg *c,
                          const CudaLayout *lo, VisionTransformer *model)
{
    PatchEmbedding *pe = vision_transformer_patch_embedding_mut(model);
    int l;

    memcpy(patch_embedding_weights_mut(pe), host + lo->patch_w,
           sizeof(float) * (size_t)c->PD * c->D);
    memcpy(patch_embedding_bias_mut(pe), host + lo->patch_b,
           sizeof(float) * (size_t)c->D);
    memcpy(vision_transformer_cls_token_data_mut(model), host + lo->cls,
           sizeof(float) * (size_t)c->D);
    memcpy(vision_transformer_position_embedding_data_mut(model), host + lo->pos,
           sizeof(float) * (size_t)c->S * c->D);

    for (l = 0; l < c->L; ++l) {
        TransformerEncoder *block =
            vision_transformer_encoder_block_mut(model, (size_t)l);
        LayerNorm *ln1 = transformer_encoder_attention_norm_mut(block);
        LayerNorm *ln2 = transformer_encoder_mlp_norm_mut(block);
        MultiHeadAttention *mha = transformer_encoder_attention_mut(block);
        MlpBlock *mlp = transformer_encoder_mlp_mut(block);

        memcpy(layer_norm_gamma_mut(ln1), host + lo->ln1_g[l],
               sizeof(float) * (size_t)c->D);
        memcpy(layer_norm_beta_mut(ln1), host + lo->ln1_b[l],
               sizeof(float) * (size_t)c->D);
        memcpy(multi_head_attention_query_weights_mut(mha), host + lo->wq[l],
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(multi_head_attention_key_weights_mut(mha), host + lo->wk[l],
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(multi_head_attention_value_weights_mut(mha), host + lo->wv[l],
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(multi_head_attention_output_weights_mut(mha), host + lo->wo[l],
               sizeof(float) * (size_t)c->D * c->D);
        memcpy(multi_head_attention_query_bias_mut(mha), host + lo->bq[l],
               sizeof(float) * (size_t)c->D);
        memcpy(multi_head_attention_key_bias_mut(mha), host + lo->bk[l],
               sizeof(float) * (size_t)c->D);
        memcpy(multi_head_attention_value_bias_mut(mha), host + lo->bv[l],
               sizeof(float) * (size_t)c->D);
        memcpy(multi_head_attention_output_bias_mut(mha), host + lo->bo[l],
               sizeof(float) * (size_t)c->D);
        memcpy(layer_norm_gamma_mut(ln2), host + lo->ln2_g[l],
               sizeof(float) * (size_t)c->D);
        memcpy(layer_norm_beta_mut(ln2), host + lo->ln2_b[l],
               sizeof(float) * (size_t)c->D);
        memcpy(mlp_input_weights_mut(mlp), host + lo->wi[l],
               sizeof(float) * (size_t)c->D * c->H);
        memcpy(mlp_input_bias_mut(mlp), host + lo->bi[l],
               sizeof(float) * (size_t)c->H);
        memcpy(mlp_output_weights_mut(mlp), host + lo->wo2[l],
               sizeof(float) * (size_t)c->H * c->D);
        memcpy(mlp_output_bias_mut(mlp), host + lo->bo2[l],
               sizeof(float) * (size_t)c->D);
    }

    memcpy(vision_transformer_classifier_weight_mut(model), host + lo->class_w,
           sizeof(float) * (size_t)c->D * c->C);
    memcpy(vision_transformer_classifier_bias_mut(model), host + lo->class_b,
           sizeof(float) * (size_t)c->C);
}

static int alloc_floats(CudaVit *cuda, float **out, size_t count)
{
    cudaError_t err = cudaMalloc((void **)out, count * sizeof(float));
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "cudaMalloc", err);
    }
    err = cudaMemset(*out, 0, count * sizeof(float));
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "cudaMemset", err);
    }
    return 0;
}

static int alloc_ints(CudaVit *cuda, int **out, size_t count)
{
    cudaError_t err = cudaMalloc((void **)out, count * sizeof(int));
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "cudaMalloc", err);
    }
    err = cudaMemset(*out, 0, count * sizeof(int));
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "cudaMemset", err);
    }
    return 0;
}

/* ------------------------------------------------------------------------- */

CudaVit *cuda_vit_create(const VisionTransformer *source, size_t batch_size)
{
    CudaVit *cuda = NULL;
    PatchEmbedding *pe;
    TransformerEncoder *block0;
    MultiHeadAttention *mha;
    MlpBlock *mlp;
    float *host = NULL;
    cudaError_t err;
    int ndev = 0;
    int l;

    if (source == NULL || batch_size == 0) {
        return NULL;
    }

    err = cudaGetDeviceCount(&ndev);
    if (err != cudaSuccess || ndev <= 0) {
        fprintf(stderr, "[cuda_vit] no CUDA-capable device found%s%s\n",
                err == cudaSuccess ? "" : ": ",
                err == cudaSuccess ? "" : cudaGetErrorString(err));
        return NULL;
    }
    err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuda_vit] cudaSetDevice failed: %s\n",
                cudaGetErrorString(err));
        return NULL;
    }

    cuda = (CudaVit *)calloc(1, sizeof(*cuda));
    if (cuda == NULL) {
        return NULL;
    }
    cuda->batch = (int)batch_size;

    pe = vision_transformer_patch_embedding_mut((VisionTransformer *)source);
    block0 = vision_transformer_encoder_block_mut((VisionTransformer *)source, 0);
    mha = transformer_encoder_attention_mut(block0);
    mlp = transformer_encoder_mlp_mut(block0);

    cuda->cfg.D = (int)patch_embedding_embedding_dimension(pe);
    cuda->cfg.P = (int)patch_embedding_num_patches(pe);
    cuda->cfg.PD = (int)patch_embedding_patch_dimension(pe);
    cuda->cfg.S = cuda->cfg.P + 1;
    cuda->cfg.C = (int)vision_transformer_number_of_classes(source);
    cuda->cfg.L = (int)vision_transformer_number_of_blocks(source);
    cuda->cfg.heads = (int)multi_head_attention_number_of_heads(mha);
    cuda->cfg.hdim = cuda->cfg.D / cuda->cfg.heads;
    cuda->cfg.H = (int)mlp_hidden_dimension(mlp);
    cuda->cfg.img_h = (int)patch_embedding_image_height(pe);
    cuda->cfg.img_w = (int)patch_embedding_image_width(pe);
    cuda->cfg.ch = (int)patch_embedding_channels(pe);
    cuda->cfg.patch = (int)patch_embedding_patch_size(pe);
    cuda->cfg.pr = (int)patch_embedding_patches_per_row(pe);
    cuda->cfg.pc = (int)patch_embedding_patches_per_column(pe);

    if (cuda->cfg.L <= 0 || cuda->cfg.L > MAX_BLOCKS
        || cuda->cfg.D <= 0 || cuda->cfg.heads <= 0
        || cuda->cfg.D % cuda->cfg.heads != 0
        || cuda->cfg.C != NUM_CLASSES || cuda->cfg.P != NUM_PATCHES
        || cuda->cfg.PD != PATCH_DIM || cuda->cfg.S != SEQ
        || cuda->cfg.img_h != IMG_H || cuda->cfg.img_w != IMG_W
        || cuda->cfg.ch != CH || cuda->cfg.patch != PATCH
        || cuda->cfg.pr != PR || cuda->cfg.pc != PC) {
        fprintf(stderr,
                "[cuda_vit] unsupported image geometry (expected 32x32x3, "
                "patch 8, 10 classes)\n");
        free(cuda);
        return NULL;
    }

    cudaMemcpyToSymbol(c_EMBED_D, &cuda->cfg.D, sizeof(int));
    cudaMemcpyToSymbol(c_HEADS, &cuda->cfg.heads, sizeof(int));
    cudaMemcpyToSymbol(c_HEAD_DIM, &cuda->cfg.hdim, sizeof(int));

    build_layout(cuda);

    {
        CudaLayout *lo = &cuda->layout;
        size_t total = lo->total;

        err = cudaMalloc((void **)&cuda->params, total * sizeof(float));
        if (err != cudaSuccess) { cuda_fail(cuda, "params", err); goto error; }
        err = cudaMalloc((void **)&cuda->grads, total * sizeof(float));
        if (err != cudaSuccess) { cuda_fail(cuda, "grads", err); goto error; }
        err = cudaMemset(cuda->grads, 0, total * sizeof(float));
        if (err != cudaSuccess) { cuda_fail(cuda, "zero grads", err); goto error; }
        err = cudaMalloc((void **)&cuda->velocity, total * sizeof(float));
        if (err != cudaSuccess) { cuda_fail(cuda, "velocity", err); goto error; }
        err = cudaMemset(cuda->velocity, 0, total * sizeof(float));
        if (err != cudaSuccess) { cuda_fail(cuda, "zero velocity", err); goto error; }

        host = (float *)calloc(total, sizeof(float));
        if (host == NULL) { cuda_fail(cuda, "host alloc", cudaSuccess); goto error; }
        pack_params(source, &cuda->cfg, lo, host);
        err = cudaMemcpy(cuda->params, host, total * sizeof(float),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) { cuda_fail(cuda, "write params", err); goto error; }
        free(host);
        host = NULL;

        cuda->PW = cuda->params + lo->patch_w;
        cuda->PB = cuda->params + lo->patch_b;
        cuda->CLS = cuda->params + lo->cls;
        cuda->POS = cuda->params + lo->pos;
        cuda->CW = cuda->params + lo->class_w;
        cuda->CB = cuda->params + lo->class_b;

        cuda->GPW = cuda->grads + lo->patch_w;
        cuda->GPB = cuda->grads + lo->patch_b;
        cuda->GCLS = cuda->grads + lo->cls;
        cuda->GPOS = cuda->grads + lo->pos;
        cuda->GCW = cuda->grads + lo->class_w;
        cuda->GCB = cuda->grads + lo->class_b;

        for (l = 0; l < cuda->cfg.L; ++l) {
            BlockPtrs *pb = &cuda->P[l];
            BlockPtrs *gb = &cuda->G[l];

            pb->ln1g = cuda->params + lo->ln1_g[l];
            pb->ln1b = cuda->params + lo->ln1_b[l];
            pb->wq = cuda->params + lo->wq[l];
            pb->wk = cuda->params + lo->wk[l];
            pb->wv = cuda->params + lo->wv[l];
            pb->wo = cuda->params + lo->wo[l];
            pb->bq = cuda->params + lo->bq[l];
            pb->bk = cuda->params + lo->bk[l];
            pb->bv = cuda->params + lo->bv[l];
            pb->bo = cuda->params + lo->bo[l];
            pb->ln2g = cuda->params + lo->ln2_g[l];
            pb->ln2b = cuda->params + lo->ln2_b[l];
            pb->wi = cuda->params + lo->wi[l];
            pb->bi = cuda->params + lo->bi[l];
            pb->wo2 = cuda->params + lo->wo2[l];
            pb->bo2 = cuda->params + lo->bo2[l];

            gb->ln1g = cuda->grads + lo->ln1_g[l];
            gb->ln1b = cuda->grads + lo->ln1_b[l];
            gb->wq = cuda->grads + lo->wq[l];
            gb->wk = cuda->grads + lo->wk[l];
            gb->wv = cuda->grads + lo->wv[l];
            gb->wo = cuda->grads + lo->wo[l];
            gb->bq = cuda->grads + lo->bq[l];
            gb->bk = cuda->grads + lo->bk[l];
            gb->bv = cuda->grads + lo->bv[l];
            gb->bo = cuda->grads + lo->bo[l];
            gb->ln2g = cuda->grads + lo->ln2_g[l];
            gb->ln2b = cuda->grads + lo->ln2_b[l];
            gb->wi = cuda->grads + lo->wi[l];
            gb->bi = cuda->grads + lo->bi[l];
            gb->wo2 = cuda->grads + lo->wo2[l];
            gb->bo2 = cuda->grads + lo->bo2[l];
        }
    }

    {
        size_t b = batch_size;
        size_t n_img = b * IMG_H * IMG_W * CH;
        size_t n_seq = b * SEQ * (size_t)cuda->cfg.D;
        size_t n_pat = b * NUM_PATCHES * (size_t)cuda->cfg.D;
        size_t n_hid = b * SEQ * (size_t)cuda->cfg.H;
        size_t n_prob = b * (size_t)cuda->cfg.heads * SEQ * SEQ;
        size_t n_feat = b * (size_t)cuda->cfg.D;

#define ALLOC_F(field, n) \
        do { if (alloc_floats(cuda, &cuda->field, (n)) != 0) goto error; } while (0)

        ALLOC_F(img, n_img);
        if (alloc_ints(cuda, &cuda->labels, b) != 0) goto error;
        ALLOC_F(logits, b * NUM_CLASSES);
        ALLOC_F(sample_loss, b);
        ALLOC_F(dlogits, b * NUM_CLASSES);
        ALLOC_F(patches, n_pat);
        ALLOC_F(dpatches, n_pat);
        ALLOC_F(final_tokens, n_seq);
        ALLOC_F(feature, n_feat);
        ALLOC_F(dfeature, n_feat);

        ALLOC_F(Q, n_seq);
        ALLOC_F(K, n_seq);
        ALLOC_F(V, n_seq);
        ALLOC_F(context, n_seq);
        ALLOC_F(prob_scratch, n_prob);
        ALLOC_F(score_grad, n_prob);
        ALLOC_F(dQ, n_seq);
        ALLOC_F(dK, n_seq);
        ALLOC_F(dV, n_seq);
        ALLOC_F(dcontext, n_seq);
        ALLOC_F(attn_out, n_seq);
        ALLOC_F(mlp_out, n_seq);
        ALLOC_F(dres1, n_seq);
        ALLOC_F(dln1, n_seq);
        ALLOC_F(dln2, n_seq);
        ALLOC_F(dhlin, n_hid);
        ALLOC_F(dh, n_hid);
        ALLOC_F(norm, n_seq);
        ALLOC_F(dout, n_seq);
        ALLOC_F(din, n_seq);

        for (l = 0; l < cuda->cfg.L; ++l) {
            ALLOC_F(block_input[l], n_seq);
            ALLOC_F(ln1[l], n_seq);
            ALLOC_F(prob[l], n_prob);
            ALLOC_F(res1[l], n_seq);
            ALLOC_F(ln2[l], n_seq);
            ALLOC_F(hidden[l], n_hid);
            ALLOC_F(hidden_act[l], n_hid);
        }
#undef ALLOC_F
    }

    return cuda;

error:
    free(host);
    cuda_vit_free(cuda);
    return NULL;
}

/* ------------------------------------------------------------------------- */

#define LAUNCH_GRID(cuda, what, n, kernel, ...)                             \
    do {                                                                    \
        int _n = (n);                                                       \
        int _blocks = (_n + CUDA_THREADS - 1) / CUDA_THREADS;               \
        kernel<<<_blocks, CUDA_THREADS>>>(__VA_ARGS__);                     \
        if (check_launch((cuda), (what)) != 0) {                            \
            return -1;                                                      \
        }                                                                   \
    } while (0)

static int gemm(CudaVit *gpu, float *X, float *W, float *B, float *Y,
                int M, int N, int K)
{
    LAUNCH_GRID(gpu, "gemm_bias", M * N, gemm_bias_k, X, W, B, Y, M, N, K);
    return 0;
}

static int gemm_dx(CudaVit *gpu, float *dY, float *W, float *dX,
                   int M, int N, int K)
{
    LAUNCH_GRID(gpu, "gemm_bwd_dx", M * K, gemm_bwd_dx_k, dY, W, dX, M, N, K);
    return 0;
}

static int gemm_dw(CudaVit *gpu, float *X, float *dY, float *dW,
                   int M, int N, int K)
{
    LAUNCH_GRID(gpu, "gemm_bwd_dw", K * N, gemm_bwd_dw_k, X, dY, dW, M, N, K);
    return 0;
}

static int colsum(CudaVit *gpu, float *M_, float *out, int rows, int cols)
{
    LAUNCH_GRID(gpu, "colsum", cols, colsum_k, M_, out, rows, cols);
    return 0;
}

static int colsum_mul(CudaVit *gpu, float *X, float *Y, float *out,
                      int rows, int cols)
{
    LAUNCH_GRID(gpu, "colsum_mul", cols, colsum_mul_k, X, Y, out, rows, cols);
    return 0;
}

static int gelu_fwd(CudaVit *gpu, float *in, float *out, int n)
{
    LAUNCH_GRID(gpu, "gelu_fwd", n, gelu_fwd_k, in, out, n);
    return 0;
}

static int gelu_bwd(CudaVit *gpu, float *og, float *in, float *ig, int n)
{
    LAUNCH_GRID(gpu, "gelu_bwd", n, gelu_bwd_k, og, in, ig, n);
    return 0;
}

static int ln_fwd(CudaVit *gpu, float *in, float *g, float *b,
                  float *out, float *norm, int rows)
{
    LAUNCH_GRID(gpu, "ln_fwd", rows, ln_fwd_k, in, g, b, out, norm, rows);
    return 0;
}

static int ln_bwd(CudaVit *gpu, float *in, float *dy, float *g,
                  float *dx, float *norm, int rows)
{
    LAUNCH_GRID(gpu, "ln_bwd", rows, ln_bwd_k, in, dy, g, dx, norm, rows);
    return 0;
}

static int attn_fwd(CudaVit *gpu, float *Q, float *K, float *V,
                    float *P, float *ctx, int batch)
{
    LAUNCH_GRID(gpu, "attn_fwd", batch * gpu->cfg.heads * SEQ, attn_fwd_k,
                Q, K, V, P, ctx, batch);
    return 0;
}

static int attn_bwd_scores(CudaVit *gpu, float *dc, float *V, float *P,
                           float *sg, int batch)
{
    LAUNCH_GRID(gpu, "attn_bwd_scores", batch * gpu->cfg.heads * SEQ,
                attn_bwd_scores_k, dc, V, P, sg, batch);
    return 0;
}

static int attn_bwd_dv(CudaVit *gpu, float *P, float *dc, float *dV, int batch)
{
    LAUNCH_GRID(gpu, "attn_bwd_dv", batch * gpu->cfg.heads * SEQ * gpu->cfg.hdim,
                attn_bwd_dv_k, P, dc, dV, batch);
    return 0;
}

static int attn_bwd_dq(CudaVit *gpu, float *sg, float *K, float *dQ, int batch)
{
    LAUNCH_GRID(gpu, "attn_bwd_dq", batch * gpu->cfg.heads * SEQ * gpu->cfg.hdim,
                attn_bwd_dq_k, sg, K, dQ, batch);
    return 0;
}

static int attn_bwd_dk(CudaVit *gpu, float *sg, float *Q, float *dK, int batch)
{
    LAUNCH_GRID(gpu, "attn_bwd_dk", batch * gpu->cfg.heads * SEQ * gpu->cfg.hdim,
                attn_bwd_dk_k, sg, Q, dK, batch);
    return 0;
}

static int addk(CudaVit *gpu, float *a, float *b, float *out, int n)
{
    LAUNCH_GRID(gpu, "add", n, add_k, a, b, out, n);
    return 0;
}

static int addi(CudaVit *gpu, float *a, float *b, int n)
{
    LAUNCH_GRID(gpu, "add_inplace", n, add_inplace_k, a, b, n);
    return 0;
}

static int zerok(CudaVit *gpu, float *a, int n)
{
    LAUNCH_GRID(gpu, "zero", n, zero_k, a, n);
    return 0;
}

static int gather_cls(CudaVit *gpu, float *tokens, float *feat, int batch)
{
    LAUNCH_GRID(gpu, "gather_cls", batch * gpu->cfg.D,
                gather_cls_k, tokens, feat, batch);
    return 0;
}

static int scatter_cls(CudaVit *gpu, float *dfeat, float *dtokens, int batch)
{
    LAUNCH_GRID(gpu, "scatter_cls", batch * gpu->cfg.D,
                scatter_cls_k, dfeat, dtokens, batch);
    return 0;
}

static int patch_fwd(CudaVit *gpu, int batch)
{
    LAUNCH_GRID(gpu, "patch_fwd", batch * NUM_PATCHES * gpu->cfg.D,
                patch_fwd_k, gpu->img, gpu->PW, gpu->PB, gpu->patches, batch);
    return 0;
}

static int patch_bwd(CudaVit *gpu, int batch)
{
    LAUNCH_GRID(gpu, "patch_bwd", PATCH_DIM * gpu->cfg.D,
                patch_bwd_k, gpu->img, gpu->dpatches, gpu->GPW, batch);
    return 0;
}

static int cls_pos_fwd(CudaVit *gpu, int batch)
{
    LAUNCH_GRID(gpu, "cls_pos_fwd", batch * SEQ * gpu->cfg.D,
                cls_pos_fwd_k, gpu->patches, gpu->CLS, gpu->POS,
                gpu->block_input[0], batch);
    return 0;
}

static int cls_pos_bwd(CudaVit *gpu, float *dY, int batch)
{
    LAUNCH_GRID(gpu, "cls_pos_bwd_grad", SEQ * gpu->cfg.D,
                cls_pos_bwd_grad_k, dY, gpu->GCLS, gpu->GPOS, batch);
    LAUNCH_GRID(gpu, "cls_pos_bwd_patch", batch * NUM_PATCHES * gpu->cfg.D,
                cls_pos_bwd_patch_k, dY, gpu->dpatches, batch);
    return 0;
}

static int softmax_ce(CudaVit *gpu, int batch)
{
    LAUNCH_GRID(gpu, "softmax_ce", batch, softmax_ce_k,
                gpu->logits, gpu->labels, gpu->dlogits, gpu->sample_loss, batch);
    return 0;
}

static int sgd_update(CudaVit *gpu, float lr)
{
    LAUNCH_GRID(gpu, "sgd_update", (int)gpu->layout.total, sgd_update_k,
                gpu->params, gpu->grads, gpu->velocity, lr,
                gpu->momentum, gpu->weight_decay, (int)gpu->layout.total);
    return 0;
}

/* ------------------------------------------------------------------------- */

static int run_forward(CudaVit *gpu, int count)
{
    CudaCfg *c = &gpu->cfg;
    int M = count * c->S;
    int l;

    if (patch_fwd(gpu, count) || cls_pos_fwd(gpu, count)) {
        return -1;
    }

    for (l = 0; l < c->L; ++l) {
        float *input = gpu->block_input[l];
        float *output = (l == c->L - 1) ? gpu->final_tokens
                                        : gpu->block_input[l + 1];

        if (ln_fwd(gpu, input, gpu->P[l].ln1g, gpu->P[l].ln1b, gpu->ln1[l],
                   gpu->norm, M)
            || gemm(gpu, gpu->ln1[l], gpu->P[l].wq, gpu->P[l].bq, gpu->Q,
                    M, c->D, c->D)
            || gemm(gpu, gpu->ln1[l], gpu->P[l].wk, gpu->P[l].bk, gpu->K,
                    M, c->D, c->D)
            || gemm(gpu, gpu->ln1[l], gpu->P[l].wv, gpu->P[l].bv, gpu->V,
                    M, c->D, c->D)
            || attn_fwd(gpu, gpu->Q, gpu->K, gpu->V, gpu->prob[l],
                        gpu->context, count)
            || gemm(gpu, gpu->context, gpu->P[l].wo, gpu->P[l].bo,
                    gpu->attn_out, M, c->D, c->D)
            || addk(gpu, input, gpu->attn_out, gpu->res1[l], M * c->D)
            || ln_fwd(gpu, gpu->res1[l], gpu->P[l].ln2g, gpu->P[l].ln2b,
                      gpu->ln2[l], gpu->norm, M)
            || gemm(gpu, gpu->ln2[l], gpu->P[l].wi, gpu->P[l].bi,
                    gpu->hidden[l], M, c->H, c->D)
            || gelu_fwd(gpu, gpu->hidden[l], gpu->hidden_act[l], M * c->H)
            || gemm(gpu, gpu->hidden_act[l], gpu->P[l].wo2, gpu->P[l].bo2,
                    gpu->mlp_out, M, c->D, c->H)
            || addk(gpu, gpu->res1[l], gpu->mlp_out, output, M * c->D)) {
            return -1;
        }
    }

    if (gather_cls(gpu, gpu->final_tokens, gpu->feature, count)
        || gemm(gpu, gpu->feature, gpu->CW, gpu->CB, gpu->logits,
                count, c->C, c->D)) {
        return -1;
    }
    return 0;
}

static int run_backward(CudaVit *gpu, int count, float lr, float *loss_out,
                        int do_update)
{
    CudaCfg *c = &gpu->cfg;
    int M = count * c->S;
    int l;
    float *dout = gpu->dout;
    float *din = gpu->din;
    float *tmp;

    if (zerok(gpu, gpu->grads, (int)gpu->layout.total)
        || softmax_ce(gpu, count)) {
        return -1;
    }

    {
        float *sl = (float *)malloc((size_t)count * sizeof(float));
        float sum = 0.0f;
        cudaError_t err;
        if (sl == NULL) {
            return cuda_fail(gpu, "loss alloc", cudaSuccess);
        }
        err = cudaMemcpy(sl, gpu->sample_loss, (size_t)count * sizeof(float),
                         cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) {
            free(sl);
            return cuda_fail(gpu, "read loss", err);
        }
        for (int i = 0; i < count; ++i) {
            sum += sl[i];
        }
        free(sl);
        if (loss_out != NULL) {
            *loss_out = sum / (float)count;
        }
    }

    if (zerok(gpu, gpu->dfeature, count * c->D)
        || gemm_dx(gpu, gpu->dlogits, gpu->CW, gpu->dfeature,
                   count, c->C, c->D)
        || gemm_dw(gpu, gpu->feature, gpu->dlogits, gpu->GCW,
                   count, c->C, c->D)
        || colsum(gpu, gpu->dlogits, gpu->GCB, count, c->C)
        || zerok(gpu, dout, count * c->S * c->D)
        || scatter_cls(gpu, gpu->dfeature, dout, count)) {
        return -1;
    }

    for (l = c->L - 1; l >= 0; --l) {
        if (zerok(gpu, gpu->dhlin, M * c->H)
            || gemm_dx(gpu, dout, gpu->P[l].wo2, gpu->dhlin, M, c->D, c->H)
            || gelu_bwd(gpu, gpu->dhlin, gpu->hidden[l], gpu->dh, M * c->H)
            || gemm_dw(gpu, gpu->hidden_act[l], dout, gpu->G[l].wo2,
                       M, c->D, c->H)
            || colsum(gpu, dout, gpu->G[l].bo2, M, c->D)
            || zerok(gpu, gpu->dln2, M * c->D)
            || gemm_dx(gpu, gpu->dh, gpu->P[l].wi, gpu->dln2, M, c->H, c->D)
            || gemm_dw(gpu, gpu->ln2[l], gpu->dh, gpu->G[l].wi,
                       M, c->H, c->D)
            || colsum(gpu, gpu->dh, gpu->G[l].bi, M, c->H)) {
            return -1;
        }

        if (ln_bwd(gpu, gpu->res1[l], gpu->dln2, gpu->P[l].ln2g,
                   gpu->dres1, gpu->norm, M)
            || colsum(gpu, gpu->dln2, gpu->G[l].ln2b, M, c->D)
            || colsum_mul(gpu, gpu->dln2, gpu->norm, gpu->G[l].ln2g, M, c->D)
            || addi(gpu, gpu->dres1, dout, M * c->D)) {
            return -1;
        }

        if (gemm(gpu, gpu->ln1[l], gpu->P[l].wq, gpu->P[l].bq, gpu->Q,
                 M, c->D, c->D)
            || gemm(gpu, gpu->ln1[l], gpu->P[l].wk, gpu->P[l].bk, gpu->K,
                    M, c->D, c->D)
            || gemm(gpu, gpu->ln1[l], gpu->P[l].wv, gpu->P[l].bv, gpu->V,
                    M, c->D, c->D)
            || attn_fwd(gpu, gpu->Q, gpu->K, gpu->V, gpu->prob_scratch,
                        gpu->context, count)) {
            return -1;
        }

        if (zerok(gpu, gpu->dcontext, M * c->D)
            || gemm_dx(gpu, gpu->dres1, gpu->P[l].wo, gpu->dcontext,
                       M, c->D, c->D)
            || gemm_dw(gpu, gpu->context, gpu->dres1, gpu->G[l].wo,
                       M, c->D, c->D)
            || colsum(gpu, gpu->dres1, gpu->G[l].bo, M, c->D)) {
            return -1;
        }

        if (attn_bwd_scores(gpu, gpu->dcontext, gpu->V, gpu->prob[l],
                            gpu->score_grad, count)
            || attn_bwd_dv(gpu, gpu->prob[l], gpu->dcontext, gpu->dV, count)
            || attn_bwd_dq(gpu, gpu->score_grad, gpu->K, gpu->dQ, count)
            || attn_bwd_dk(gpu, gpu->score_grad, gpu->Q, gpu->dK, count)) {
            return -1;
        }

        if (zerok(gpu, gpu->dln1, M * c->D)
            || gemm_dx(gpu, gpu->dQ, gpu->P[l].wq, gpu->dln1, M, c->D, c->D)
            || gemm_dx(gpu, gpu->dK, gpu->P[l].wk, gpu->dln1, M, c->D, c->D)
            || gemm_dx(gpu, gpu->dV, gpu->P[l].wv, gpu->dln1, M, c->D, c->D)
            || gemm_dw(gpu, gpu->ln1[l], gpu->dQ, gpu->G[l].wq,
                       M, c->D, c->D)
            || colsum(gpu, gpu->dQ, gpu->G[l].bq, M, c->D)
            || gemm_dw(gpu, gpu->ln1[l], gpu->dK, gpu->G[l].wk,
                       M, c->D, c->D)
            || colsum(gpu, gpu->dK, gpu->G[l].bk, M, c->D)
            || gemm_dw(gpu, gpu->ln1[l], gpu->dV, gpu->G[l].wv,
                       M, c->D, c->D)
            || colsum(gpu, gpu->dV, gpu->G[l].bv, M, c->D)) {
            return -1;
        }

        if (ln_bwd(gpu, gpu->block_input[l], gpu->dln1, gpu->P[l].ln1g,
                   din, gpu->norm, M)
            || colsum(gpu, gpu->dln1, gpu->G[l].ln1b, M, c->D)
            || colsum_mul(gpu, gpu->dln1, gpu->norm, gpu->G[l].ln1g, M, c->D)
            || addi(gpu, din, gpu->dres1, M * c->D)) {
            return -1;
        }

        tmp = dout;
        dout = din;
        din = tmp;
    }

    if (cls_pos_bwd(gpu, dout, count)
        || patch_bwd(gpu, count)
        || colsum(gpu, gpu->dpatches, gpu->GPB, count * c->P, c->D)) {
        return -1;
    }

    if (do_update && sgd_update(gpu, lr)) {
        return -1;
    }

    {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            return cuda_fail(gpu, "cudaDeviceSynchronize", err);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------- */

int cuda_vit_forward(CudaVit *cuda, const float *images, size_t count,
                     float *logits_out)
{
    cudaError_t err;

    if (cuda == NULL || images == NULL || logits_out == NULL || count == 0
        || count > (size_t)cuda->batch) {
        return -1;
    }

    err = cudaMemcpy(cuda->img, images,
                     count * (size_t)IMG_H * IMG_W * CH * sizeof(float),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "write images", err);
    }

    if (run_forward(cuda, (int)count)) {
        return -1;
    }

    err = cudaMemcpy(logits_out, cuda->logits,
                     count * (size_t)NUM_CLASSES * sizeof(float),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "read logits", err);
    }
    err = cudaDeviceSynchronize();
    return err == cudaSuccess ? 0 : cuda_fail(cuda, "cudaDeviceSynchronize", err);
}

int cuda_vit_train_batch(CudaVit *cuda, const float *images,
                         const size_t *labels, size_t count,
                         float learning_rate, float *loss)
{
    cudaError_t err;
    int *labels_i;

    if (cuda == NULL || images == NULL || labels == NULL || count == 0
        || count > (size_t)cuda->batch || learning_rate <= 0.0f) {
        return -1;
    }

    err = cudaMemcpy(cuda->img, images,
                     count * (size_t)IMG_H * IMG_W * CH * sizeof(float),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "write images", err);
    }

    labels_i = (int *)malloc(count * sizeof(int));
    if (labels_i == NULL) {
        return cuda_fail(cuda, "labels alloc", cudaSuccess);
    }
    for (size_t i = 0; i < count; ++i) {
        labels_i[i] = (int)labels[i];
    }
    err = cudaMemcpy(cuda->labels, labels_i, count * sizeof(int),
                     cudaMemcpyHostToDevice);
    free(labels_i);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "write labels", err);
    }

    if (run_forward(cuda, (int)count)) {
        return -1;
    }
    if (run_backward(cuda, (int)count, learning_rate, loss, 1)) {
        return -1;
    }
    return 0;
}

int cuda_vit_compute_grads(CudaVit *cuda, const float *images,
                           const size_t *labels, size_t count, float *loss)
{
    cudaError_t err;
    int *labels_i;

    if (cuda == NULL || images == NULL || labels == NULL || count == 0
        || count > (size_t)cuda->batch) {
        return -1;
    }

    err = cudaMemcpy(cuda->img, images,
                     count * (size_t)IMG_H * IMG_W * CH * sizeof(float),
                     cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "write images", err);
    }

    labels_i = (int *)malloc(count * sizeof(int));
    if (labels_i == NULL) {
        return cuda_fail(cuda, "labels alloc", cudaSuccess);
    }
    for (size_t i = 0; i < count; ++i) {
        labels_i[i] = (int)labels[i];
    }
    err = cudaMemcpy(cuda->labels, labels_i, count * sizeof(int),
                     cudaMemcpyHostToDevice);
    free(labels_i);
    if (err != cudaSuccess) {
        return cuda_fail(cuda, "write labels", err);
    }

    if (run_forward(cuda, (int)count)) {
        return -1;
    }
    return run_backward(cuda, (int)count, 0.0f, loss, 0);
}

int cuda_vit_read_params(CudaVit *cuda, float *host_out)
{
    cudaError_t err;
    if (cuda == NULL || host_out == NULL) {
        return -1;
    }
    err = cudaMemcpy(host_out, cuda->params,
                     cuda->layout.total * sizeof(float),
                     cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? 0 : cuda_fail(cuda, "read params", err);
}

int cuda_vit_write_params(CudaVit *cuda, const float *host_in)
{
    cudaError_t err;
    if (cuda == NULL || host_in == NULL) {
        return -1;
    }
    err = cudaMemcpy(cuda->params, host_in,
                     cuda->layout.total * sizeof(float),
                     cudaMemcpyHostToDevice);
    return err == cudaSuccess ? 0 : cuda_fail(cuda, "write params", err);
}

int cuda_vit_read_grads(CudaVit *cuda, float *host_out)
{
    cudaError_t err;
    if (cuda == NULL || host_out == NULL) {
        return -1;
    }
    err = cudaMemcpy(host_out, cuda->grads,
                     cuda->layout.total * sizeof(float),
                     cudaMemcpyDeviceToHost);
    return err == cudaSuccess ? 0 : cuda_fail(cuda, "read grads", err);
}

int cuda_vit_sync_to_cpu(CudaVit *cuda, VisionTransformer *model)
{
    float *host;
    cudaError_t err;

    if (cuda == NULL || model == NULL) {
        return -1;
    }
    host = (float *)malloc(cuda->layout.total * sizeof(float));
    if (host == NULL) {
        return cuda_fail(cuda, "sync alloc", cudaSuccess);
    }
    err = cudaMemcpy(host, cuda->params,
                     cuda->layout.total * sizeof(float),
                     cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        free(host);
        return cuda_fail(cuda, "read params", err);
    }
    unpack_params(host, &cuda->cfg, &cuda->layout, model);
    free(host);
    return 0;
}

size_t cuda_vit_parameter_count(const CudaVit *cuda)
{
    return cuda == NULL ? 0 : cuda->layout.total;
}

void cuda_vit_set_optimizer(CudaVit *cuda, float momentum, float weight_decay)
{
    if (cuda != NULL) {
        cuda->momentum = momentum;
        cuda->weight_decay = weight_decay;
    }
}

void cuda_vit_free(CudaVit *cuda)
{
    int l;

    if (cuda == NULL) {
        return;
    }

#define FREE_P(ptr)                                                         \
    do {                                                                    \
        if ((ptr) != NULL) {                                                \
            cudaFree((ptr));                                                \
            (ptr) = NULL;                                                   \
        }                                                                   \
    } while (0)

    FREE_P(cuda->params);
    FREE_P(cuda->grads);
    FREE_P(cuda->velocity);
    FREE_P(cuda->img);
    FREE_P(cuda->labels);
    FREE_P(cuda->logits);
    FREE_P(cuda->sample_loss);
    FREE_P(cuda->dlogits);
    FREE_P(cuda->patches);
    FREE_P(cuda->dpatches);
    FREE_P(cuda->final_tokens);
    FREE_P(cuda->feature);
    FREE_P(cuda->dfeature);
    FREE_P(cuda->Q);
    FREE_P(cuda->K);
    FREE_P(cuda->V);
    FREE_P(cuda->context);
    FREE_P(cuda->prob_scratch);
    FREE_P(cuda->score_grad);
    FREE_P(cuda->dQ);
    FREE_P(cuda->dK);
    FREE_P(cuda->dV);
    FREE_P(cuda->dcontext);
    FREE_P(cuda->attn_out);
    FREE_P(cuda->mlp_out);
    FREE_P(cuda->dres1);
    FREE_P(cuda->dln1);
    FREE_P(cuda->dln2);
    FREE_P(cuda->dhlin);
    FREE_P(cuda->dh);
    FREE_P(cuda->norm);
    FREE_P(cuda->dout);
    FREE_P(cuda->din);

    for (l = 0; l < MAX_BLOCKS; ++l) {
        FREE_P(cuda->block_input[l]);
        FREE_P(cuda->ln1[l]);
        FREE_P(cuda->prob[l]);
        FREE_P(cuda->res1[l]);
        FREE_P(cuda->ln2[l]);
        FREE_P(cuda->hidden[l]);
        FREE_P(cuda->hidden_act[l]);
    }
#undef FREE_P

    free(cuda);
}
