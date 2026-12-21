/*
 * OpenCL kernels for the batched Vision Transformer trainer.
 *
 * All tensors are row-major and use float32.  The structural dimensions are
 * fixed by the host via -D build options and must match the CPU model:
 *
 *   IMG_H, IMG_W       image size (32 x 32)
 *   CH                  channels (3)
 *   PATCH               patch size (8)
 *   PR, PC              patches per row / column (4, 4)
 *   NUM_PATCHES         = PR * PC (16)
 *   PATCH_DIM           = PATCH * PATCH * CH (192)
 *   SEQ                 = NUM_PATCHES + 1 (17, includes CLS token)
 *   EMBED_D             embedding dimension (64)
 *   HEADS               number of attention heads (4)
 *   HEAD_DIM            = EMBED_D / HEADS (16)
 *   MLP_HIDDEN          MLP hidden dimension (256)
 *   NUM_CLASSES         number of classes (10)
 *
 * Batched matrices use a leading batch dimension B; the host folds B into the
 * row count M wherever a plain GEMM applies (e.g. M = B * SEQ).
 */

#ifndef EMBED_D
#define EMBED_D 64
#endif
#ifndef HEADS
#define HEADS 4
#endif
#ifndef HEAD_DIM
#define HEAD_DIM 16
#endif
#ifndef MLP_HIDDEN
#define MLP_HIDDEN 256
#endif
#ifndef NUM_CLASSES
#define NUM_CLASSES 10
#endif
#ifndef SEQ
#define SEQ 17
#endif
#ifndef NUM_PATCHES
#define NUM_PATCHES 16
#endif
#ifndef PATCH_DIM
#define PATCH_DIM 192
#endif
#ifndef IMG_H
#define IMG_H 32
#endif
#ifndef IMG_W
#define IMG_W 32
#endif
#ifndef CH
#define CH 3
#endif
#ifndef PATCH
#define PATCH 8
#endif
#ifndef PR
#define PR 4
#endif
#ifndef PC
#define PC 4
#endif

#define GELU_C  0.7978845608f
#define GELU_CC 0.044715f

static inline float gelu_f(float x)
{
    float inner = GELU_C * (x + GELU_CC * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

static inline float gelu_df(float x)
{
    float inner = GELU_C * (x + GELU_CC * x * x * x);
    float t = tanh(inner);
    float inner_d = GELU_C * (1.0f + 3.0f * GELU_CC * x * x);
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * inner_d;
}

/* ============================ patch embedding ============================ */

/* img[B, IMG_H, IMG_W, CH] -> out[B, NUM_PATCHES, EMBED_D], W[PATCH_DIM, EMBED_D] */
__kernel void patch_fwd(__global const float *img,
                              __global const float *W,
                              __global const float *bias,
                              __global float *out,
                              int batch)
{
    int b = get_global_id(0);
    int p = get_global_id(1);
    int e = get_global_id(2);
    if (b >= batch) {
        return;
    }

    float value = bias[e];
    for (int k = 0; k < PATCH_DIM; ++k) {
        int r = k / (PATCH * CH);
        int rem = k % (PATCH * CH);
        int c = rem / CH;
        int ch = rem % CH;
        int pr = p / PC;
        int pc = p % PC;
        int ir = pr * PATCH + r;
        int ic = pc * PATCH + c;
        int pixel = (ir * IMG_W + ic) * CH + ch;
        value += img[b * (IMG_H * IMG_W * CH) + pixel] * W[k * EMBED_D + e];
    }
    out[(b * NUM_PATCHES + p) * EMBED_D + e] = value;
}

/* dW[PATCH_DIM, EMBED_D] += sum_{b,p} img[b, pixel(p,k)] * dY[b, p, e] */
__kernel void patch_bwd(__global const float *img,
                              __global const float *dY,
                              __global float *dW,
                              int batch)
{
    int k = get_global_id(0);
    int e = get_global_id(1);
    if (k >= PATCH_DIM || e >= EMBED_D) {
        return;
    }

    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        for (int p = 0; p < NUM_PATCHES; ++p) {
            int r = k / (PATCH * CH);
            int rem = k % (PATCH * CH);
            int c = rem / CH;
            int ch = rem % CH;
            int pr = p / PC;
            int pc = p % PC;
            int ir = pr * PATCH + r;
            int ic = pc * PATCH + c;
            int pixel = (ir * IMG_W + ic) * CH + ch;
            acc += img[b * (IMG_H * IMG_W * CH) + pixel]
                   * dY[(b * NUM_PATCHES + p) * EMBED_D + e];
        }
    }
    dW[k * EMBED_D + e] += acc;
}

/* ==================== CLS token + positional embedding =================== */

/* patches[B, NUM_PATCHES, EMBED_D] + cls + pos -> out[B, SEQ, EMBED_D] */
__kernel void cls_pos_fwd(__global const float *patches,
                          __global const float *cls,
                          __global const float *pos,
                          __global float *out,
                          int batch)
{
    int idx = get_global_id(0);
    int total = SEQ * EMBED_D;
    int b = idx / total;
    int rem = idx % total;
    int t = rem / EMBED_D;
    int e = rem % EMBED_D;
    if (b >= batch) {
        return;
    }

    float v;
    if (t == 0) {
        v = cls[e];
    } else {
        v = patches[(b * NUM_PATCHES + (t - 1)) * EMBED_D + e];
    }
    out[(b * SEQ + t) * EMBED_D + e] = v + pos[t * EMBED_D + e];
}

/* dY[B, SEQ, EMBED_D] -> dcls, dpos (accumulate over batch) */
__kernel void cls_pos_bwd_grad(__global const float *dY,
                               __global float *dcls,
                               __global float *dpos,
                               int batch)
{
    int idx = get_global_id(0);
    int t = idx / EMBED_D;
    int e = idx % EMBED_D;
    if (t >= SEQ || e >= EMBED_D) {
        return;
    }

    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        acc += dY[(b * SEQ + t) * EMBED_D + e];
    }
    if (t == 0) {
        dcls[e] += acc;
    }
    dpos[t * EMBED_D + e] += acc;
}

/* dY[B, SEQ, EMBED_D] -> dpatches[B, NUM_PATCHES, EMBED_D] (t >= 1 only) */
__kernel void cls_pos_bwd_patch(__global const float *dY,
                                __global float *dpatches,
                                int batch)
{
    int idx = get_global_id(0);
    int total = NUM_PATCHES * EMBED_D;
    int b = idx / total;
    int rem = idx % total;
    int t = rem / EMBED_D;
    int e = rem % EMBED_D;
    if (b >= batch) {
        return;
    }
    dpatches[(b * NUM_PATCHES + t) * EMBED_D + e] =
        dY[(b * SEQ + (t + 1)) * EMBED_D + e];
}

/* ============================ generic GEMM =============================== */

/* Y[M, N] = X[M, K] @ W[K, N] + bias[N] */
__kernel void gemm_bias(__global const float *X,
                        __global const float *W,
                        __global const float *bias,
                        __global float *Y,
                        int M, int N, int K)
{
    int m = get_global_id(0);
    int n = get_global_id(1);
    if (m >= M || n >= N) {
        return;
    }

    float acc = bias[n];
    for (int k = 0; k < K; ++k) {
        acc += X[m * K + k] * W[k * N + n];
    }
    Y[m * N + n] = acc;
}

/* dX[M, K] += dY[M, N] @ W^T[K, N]  (W is [K, N]) */
__kernel void gemm_bwd_dx(__global const float *dY,
                          __global const float *W,
                          __global float *dX,
                          int M, int N, int K)
{
    int m = get_global_id(0);
    int k = get_global_id(1);
    if (m >= M || k >= K) {
        return;
    }

    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        acc += dY[m * N + n] * W[k * N + n];
    }
    dX[m * K + k] += acc;
}

/* dW[K, N] += X^T[M, K] @ dY[M, N] */
__kernel void gemm_bwd_dw(__global const float *X,
                          __global const float *dY,
                          __global float *dW,
                          int M, int N, int K)
{
    int k = get_global_id(0);
    int n = get_global_id(1);
    if (k >= K || n >= N) {
        return;
    }

    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        acc += X[m * K + k] * dY[m * N + n];
    }
    dW[k * N + n] += acc;
}

/* out[N] += sum over rows of M_[R, N] */
__kernel void colsum(__global const float *M_,
                     __global float *out,
                     int rows, int cols)
{
    int n = get_global_id(0);
    if (n >= cols) {
        return;
    }

    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += M_[r * cols + n];
    }
    out[n] += acc;
}

/* out[N] += sum over rows of X[R, N] * Y[R, N] */
__kernel void colsum_mul(__global const float *X,
                         __global const float *Y,
                         __global float *out,
                         int rows, int cols)
{
    int n = get_global_id(0);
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

__kernel void gelu_fwd(__global const float *in, __global float *out, int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    out[i] = gelu_f(in[i]);
}

/* in_grad[i] = out_grad[i] * gelu'(in[i]) */
__kernel void gelu_bwd(__global const float *out_grad,
                       __global const float *in,
                       __global float *in_grad,
                       int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    in_grad[i] = out_grad[i] * gelu_df(in[i]);
}

/* ============================ layer norm ================================= */

/*
 * Row-wise LayerNorm over EMBED_D.  Writes normalized activations into
 * `norm` (shape [rows, EMBED_D]) for the gamma-gradient pass.
 */
__kernel void ln_fwd(__global const float *in,
                            __global const float *gamma,
                            __global const float *beta,
                            __global float *out,
                            __global float *norm,
                            int rows)
{
    int r = get_global_id(0);
    if (r >= rows) {
        return;
    }

    float mean = 0.0f;
    for (int c = 0; c < EMBED_D; ++c) {
        mean += in[r * EMBED_D + c];
    }
    mean /= (float)EMBED_D;

    float var = 0.0f;
    for (int c = 0; c < EMBED_D; ++c) {
        float d = in[r * EMBED_D + c] - mean;
        var += d * d;
    }
    var /= (float)EMBED_D;

    float inv = 1.0f / sqrt(var + 1e-5f);
    for (int c = 0; c < EMBED_D; ++c) {
        float xh = (in[r * EMBED_D + c] - mean) * inv;
        norm[r * EMBED_D + c] = xh;
        out[r * EMBED_D + c] = gamma[c] * xh + beta[c];
    }
}

/*
 * Backward: writes dX and the per-row normalized activations into `norm`.
 * dgamma / dbeta are computed afterwards with colsum_mul / colsum.
 */
__kernel void ln_bwd(__global const float *in,
                            __global const float *dy,
                            __global const float *gamma,
                            __global float *dx,
                            __global float *norm,
                            int rows)
{
    int r = get_global_id(0);
    if (r >= rows) {
        return;
    }

    float mean = 0.0f;
    for (int c = 0; c < EMBED_D; ++c) {
        mean += in[r * EMBED_D + c];
    }
    mean /= (float)EMBED_D;

    float var = 0.0f;
    for (int c = 0; c < EMBED_D; ++c) {
        float d = in[r * EMBED_D + c] - mean;
        var += d * d;
    }
    var /= (float)EMBED_D;

    float inv = 1.0f / sqrt(var + 1e-5f);

    float sum_sg = 0.0f;
    float sum_sgn = 0.0f;
    for (int c = 0; c < EMBED_D; ++c) {
        float xh = (in[r * EMBED_D + c] - mean) * inv;
        float sg = gamma[c] * dy[r * EMBED_D + c];
        norm[r * EMBED_D + c] = xh;
        sum_sg += sg;
        sum_sgn += sg * xh;
    }

    float D = (float)EMBED_D;
    for (int c = 0; c < EMBED_D; ++c) {
        float xh = (in[r * EMBED_D + c] - mean) * inv;
        float sg = gamma[c] * dy[r * EMBED_D + c];
        dx[r * EMBED_D + c] = inv * (sg * D - sum_sg - xh * sum_sgn) / D;
    }
}

/* ============================ attention ================================== */

/*
 * Self-attention over SEQ tokens for a whole batch.
 * Q, K, V: [B, SEQ, EMBED_D]
 * P:       [B, HEADS, SEQ, SEQ] (softmax probabilities)
 * context: [B, SEQ, EMBED_D]
 * One work-item per (b, head, query).
 */
__kernel void attn_fwd(__global const float *Q,
                       __global const float *K,
                       __global const float *V,
                       __global float *P,
                       __global float *context,
                       int batch)
{
    int idx = get_global_id(0);
    int b = idx / (HEADS * SEQ);
    int r = idx % (HEADS * SEQ);
    int h = r / SEQ;
    int q = r % SEQ;
    if (b >= batch) {
        return;
    }

    float scale = 1.0f / sqrt((float)HEAD_DIM);
    float scores[SEQ];
    float maxv = -INFINITY;

    for (int k = 0; k < SEQ; ++k) {
        float s = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            s += Q[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d]
                 * K[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d];
        }
        s *= scale;
        scores[k] = s;
        maxv = fmax(maxv, s);
    }

    float sum = 0.0f;
    for (int k = 0; k < SEQ; ++k) {
        float e = exp(scores[k] - maxv);
        scores[k] = e;
        sum += e;
    }

    for (int k = 0; k < SEQ; ++k) {
        P[((b * HEADS + h) * SEQ + q) * SEQ + k] = scores[k] / sum;
    }
    for (int d = 0; d < HEAD_DIM; ++d) {
        float c = 0.0f;
        for (int k = 0; k < SEQ; ++k) {
            c += (scores[k] / sum)
                 * V[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d];
        }
        context[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d] = c;
    }
}

/* score_grad[B, HEADS, SEQ, SEQ] from dcontext, V, P */
__kernel void attn_bwd_scores(__global const float *dcontext,
                              __global const float *V,
                              __global const float *P,
                              __global float *score_grad,
                              int batch)
{
    int idx = get_global_id(0);
    int b = idx / (HEADS * SEQ);
    int r = idx % (HEADS * SEQ);
    int h = r / SEQ;
    int q = r % SEQ;
    if (b >= batch) {
        return;
    }

    float scale = 1.0f / sqrt((float)HEAD_DIM);
    float cdot[SEQ];
    float attn_dot = 0.0f;

    for (int k = 0; k < SEQ; ++k) {
        float c = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            c += dcontext[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d]
                 * V[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d];
        }
        cdot[k] = c;
        attn_dot += P[((b * HEADS + h) * SEQ + q) * SEQ + k] * c;
    }

    for (int k = 0; k < SEQ; ++k) {
        float p = P[((b * HEADS + h) * SEQ + q) * SEQ + k];
        score_grad[((b * HEADS + h) * SEQ + q) * SEQ + k] =
            p * (cdot[k] - attn_dot) * scale;
    }
}

/* dV[B, SEQ, EMBED_D]: dV[b,k,hd+d] = sum_q P[b,h,q,k] * dcontext[b,q,hd+d] */
__kernel void attn_bwd_dv(__global const float *P,
                          __global const float *dcontext,
                          __global float *dV,
                          int batch)
{
    int idx = get_global_id(0);
    int per_head = SEQ * HEAD_DIM;
    int bh = idx / per_head;
    int rem = idx % per_head;
    int k = rem / HEAD_DIM;
    int d = rem % HEAD_DIM;
    int b = bh / HEADS;
    int h = bh % HEADS;
    if (b >= batch) {
        return;
    }

    float acc = 0.0f;
    for (int q = 0; q < SEQ; ++q) {
        acc += P[((b * HEADS + h) * SEQ + q) * SEQ + k]
               * dcontext[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d];
    }
    dV[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d] = acc;
}

/* dQ[b,q,hd+d] = sum_k score_grad[b,h,q,k] * K[b,k,hd+d] */
__kernel void attn_bwd_dq(__global const float *score_grad,
                          __global const float *K,
                          __global float *dQ,
                          int batch)
{
    int idx = get_global_id(0);
    int per_head = SEQ * HEAD_DIM;
    int bh = idx / per_head;
    int rem = idx % per_head;
    int q = rem / HEAD_DIM;
    int d = rem % HEAD_DIM;
    int b = bh / HEADS;
    int h = bh % HEADS;
    if (b >= batch) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < SEQ; ++k) {
        acc += score_grad[((b * HEADS + h) * SEQ + q) * SEQ + k]
               * K[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d];
    }
    dQ[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d] = acc;
}

/* dK[b,k,hd+d] = sum_q score_grad[b,h,q,k] * Q[b,q,hd+d] */
__kernel void attn_bwd_dk(__global const float *score_grad,
                          __global const float *Q,
                          __global float *dK,
                          int batch)
{
    int idx = get_global_id(0);
    int per_head = SEQ * HEAD_DIM;
    int bh = idx / per_head;
    int rem = idx % per_head;
    int k = rem / HEAD_DIM;
    int d = rem % HEAD_DIM;
    int b = bh / HEADS;
    int h = bh % HEADS;
    if (b >= batch) {
        return;
    }

    float acc = 0.0f;
    for (int q = 0; q < SEQ; ++q) {
        acc += score_grad[((b * HEADS + h) * SEQ + q) * SEQ + k]
               * Q[(b * SEQ + q) * EMBED_D + h * HEAD_DIM + d];
    }
    dK[(b * SEQ + k) * EMBED_D + h * HEAD_DIM + d] = acc;
}

/* ============================ classifier ================================= */

/* feature[b, e] = tokens[b, 0, e]  (CLS token of the final block output) */
__kernel void gather_cls(__global const float *tokens,
                         __global float *feature,
                         int batch)
{
    int idx = get_global_id(0);
    int b = idx / EMBED_D;
    int e = idx % EMBED_D;
    if (b >= batch) {
        return;
    }
    feature[b * EMBED_D + e] = tokens[(b * SEQ) * EMBED_D + e];
}

/* dtokens[b, 0, e] = dfeature[b, e] (caller must zero dtokens first) */
__kernel void scatter_cls(__global const float *dfeature,
                          __global float *dtokens,
                          int batch)
{
    int idx = get_global_id(0);
    int b = idx / EMBED_D;
    int e = idx % EMBED_D;
    if (b >= batch) {
        return;
    }
    dtokens[(b * SEQ) * EMBED_D + e] = dfeature[b * EMBED_D + e];
}

/* ============================ loss ======================================= */

/*
 * Mean cross-entropy with softmax (stable).  Writes the mean loss into
 * loss[0] (via a temporary per-batch-sum followed by a host reduction is
 * avoided: each work-item accumulates its own sample and atomically adds to a
 * single float using a work-item per sample and a second pass is unnecessary,
 * so we sum on the host instead).  We write per-sample losses to `sample_loss`
 * and dlogits[b, c] = (softmax - onehot) / batch.
 */
__kernel void softmax_ce(__global const float *logits,
                         __global const int *labels,
                         __global float *dlogits,
                         __global float *sample_loss,
                         int batch)
{
    int b = get_global_id(0);
    if (b >= batch) {
        return;
    }

    float maxv = -INFINITY;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        maxv = fmax(maxv, logits[b * NUM_CLASSES + c]);
    }
    float sum = 0.0f;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        sum += exp(logits[b * NUM_CLASSES + c] - maxv);
    }
    int target = labels[b];
    float loss = log(sum) + maxv - logits[b * NUM_CLASSES + target];
    sample_loss[b] = loss;

    float inv = 1.0f / (float)batch;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float p = exp(logits[b * NUM_CLASSES + c] - maxv) / sum;
        dlogits[b * NUM_CLASSES + c] = (p - (c == target ? 1.0f : 0.0f)) * inv;
    }
}

/* ============================ update ===================================== */

/* SGD with momentum + L2 weight decay:
 *   v = momentum * v + grad + weight_decay * param
 *   param -= lr * v
 */
__kernel void sgd_update(__global float *param,
                         __global const float *grad,
                         __global float *velocity,
                         float lr,
                         float momentum,
                         float weight_decay,
                         int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    velocity[i] = momentum * velocity[i] + grad[i] + weight_decay * param[i];
    param[i] -= lr * velocity[i];
}

__kernel void add(__global const float *a,
                  __global const float *b,
                  __global float *out,
                  int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    out[i] = a[i] + b[i];
}

__kernel void add_inplace(__global float *a,
                          __global const float *b,
                          int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    a[i] += b[i];
}

__kernel void zero(__global float *a, int n)
{
    int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    a[i] = 0.0f;
}
