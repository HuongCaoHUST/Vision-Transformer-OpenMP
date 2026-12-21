#include "opencl_vit.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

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
#define MAX_PLATFORMS 8
#define MAX_DEVICES_PER_PLATFORM 16
#define MAX_CANDIDATES 64

typedef struct {
    int D;       /* embedding dimension */
    int H;       /* MLP hidden dimension */
    int C;       /* number of classes */
    int L;       /* number of encoder blocks */
    int P;       /* number of patches */
    int S;       /* sequence length = P + 1 */
    int PD;      /* patch dimension (patch*patch*ch) */
    int heads;
    int hdim;
    int img_h, img_w, ch, patch, pr, pc;
} GpuCfg;

typedef struct {
    size_t patch_w, patch_b, cls, pos;
    size_t class_w, class_b;
    size_t ln1_g[MAX_BLOCKS], ln1_b[MAX_BLOCKS];
    size_t wq[MAX_BLOCKS], wk[MAX_BLOCKS], wv[MAX_BLOCKS], wo[MAX_BLOCKS];
    size_t bq[MAX_BLOCKS], bk[MAX_BLOCKS], bv[MAX_BLOCKS], bo[MAX_BLOCKS];
    size_t ln2_g[MAX_BLOCKS], ln2_b[MAX_BLOCKS];
    size_t wi[MAX_BLOCKS], bi[MAX_BLOCKS], wo2[MAX_BLOCKS], bo2[MAX_BLOCKS];
    size_t total;
} Layout;

typedef struct {
    cl_mem ln1g, ln1b, wq, wk, wv, wo, bq, bk, bv, bo, ln2g, ln2b, wi, bi, wo2, bo2;
} BlockBufs;

struct GpuVit {
    GpuCfg cfg;
    Layout layout;
    int batch;
    char error[256];
    float momentum;
    float weight_decay;

    cl_context ctx;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k_patch_fwd, k_patch_bwd, k_cls_pos_fwd, k_cls_pos_bwd_grad, k_cls_pos_bwd_patch;
    cl_kernel k_gemm_bias, k_gemm_bwd_dx, k_gemm_bwd_dw;
    cl_kernel k_colsum, k_colsum_mul;
    cl_kernel k_gelu_fwd, k_gelu_bwd;
    cl_kernel k_ln_fwd, k_ln_bwd;
    cl_kernel k_attn_fwd, k_attn_bwd_scores, k_attn_bwd_dv, k_attn_bwd_dq, k_attn_bwd_dk;
    cl_kernel k_gather_cls, k_scatter_cls, k_softmax_ce;
    cl_kernel k_sgd_update, k_add, k_add_inplace, k_zero;

    cl_mem params;
    cl_mem grads;
    cl_mem velocity;
    cl_mem PW, PB, CLS, POS, CW, CB;
    cl_mem GPW, GPB, GCLS, GPOS, GCW, GCB;
    BlockBufs P[MAX_BLOCKS];
    BlockBufs G[MAX_BLOCKS];

    cl_mem img, labels, logits, sample_loss, dlogits;
    cl_mem patches, dpatches, final_tokens, feature, dfeature;
    cl_mem block_input[MAX_BLOCKS], ln1[MAX_BLOCKS], prob[MAX_BLOCKS], res1[MAX_BLOCKS];
    cl_mem ln2[MAX_BLOCKS], hidden[MAX_BLOCKS], hidden_act[MAX_BLOCKS];
    cl_mem Q, K, V, context, prob_scratch, score_grad, dQ, dK, dV, dcontext;
    cl_mem attn_out, mlp_out, dres1, dln1, dln2, dhlin, dh, norm, dout, din;
};

static void set_error(GpuVit *gpu, const char *fmt, cl_int code)
{
    if (code != CL_SUCCESS) {
        snprintf(gpu->error, sizeof(gpu->error), "%s (OpenCL error %d)", fmt, (int)code);
    } else {
        snprintf(gpu->error, sizeof(gpu->error), "%s", fmt);
    }
    fprintf(stderr, "[opencl_vit] %s\n", gpu->error);
}

static int fail(GpuVit *gpu, const char *fmt, cl_int code)
{
    set_error(gpu, fmt, code);
    return -1;
}

static cl_mem mkbuf(cl_context ctx, size_t bytes, cl_int *err)
{
    return clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, err);
}

static cl_mem subbuf(cl_mem base, size_t off, size_t bytes, cl_int *err)
{
    cl_buffer_region region;
    region.origin = off;
    region.size = bytes;
    return clCreateSubBuffer(base, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION,
                             &region, err);
}

static int read_file(const char *path, char **out, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    long len;
    char *buf;

    if (f == NULL) {
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    len = ftell(f);
    if (len < 0) {
        fclose(f);
        return -1;
    }
    rewind(f);
    buf = (char *)malloc((size_t)len + 1);
    if (buf == NULL) {
        fclose(f);
        return -1;
    }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return -1;
    }
    buf[len] = '\0';
    fclose(f);
    *out = buf;
    *out_len = (size_t)len;
    return 0;
}

static void device_identity(cl_device_id device, char *vendor, size_t vendor_sz,
                            char *name, size_t name_sz)
{
    vendor[0] = '\0';
    name[0] = '\0';
    if (clGetDeviceInfo(device, CL_DEVICE_VENDOR, vendor_sz, vendor, NULL) != CL_SUCCESS) {
        vendor[0] = '\0';
    }
    if (clGetDeviceInfo(device, CL_DEVICE_NAME, name_sz, name, NULL) != CL_SUCCESS) {
        name[0] = '\0';
    }
}

static void ascii_lower(char *dst, size_t dst_sz, const char *src)
{
    size_t i;
    for (i = 0; src[i] != '\0' && i + 1 < dst_sz; ++i) {
        char c = src[i];
        if (c >= 'A' && c <= 'Z') {
            c = (char)(c - 'A' + 'a');
        }
        dst[i] = c;
    }
    dst[i] = '\0';
}

/* Case-insensitive substring match of `filter` against "vendor name". */
static int device_matches(cl_device_id device, const char *filter)
{
    char vendor[256];
    char name[256];
    char combined[512];
    char lower[512];
    char filter_lower[256];

    if (filter == NULL || filter[0] == '\0') {
        return 1;
    }
    device_identity(device, vendor, sizeof(vendor), name, sizeof(name));
    snprintf(combined, sizeof(combined), "%s %s", vendor, name);
    ascii_lower(lower, sizeof(lower), combined);
    ascii_lower(filter_lower, sizeof(filter_lower), filter);
    return strstr(lower, filter_lower) != NULL;
}

/*
 * Pick an OpenCL device.  By default the first GPU device is chosen (as
 * before), but two environment variables let the caller select explicitly:
 *
 *   OPENCL_DEVICE_VENDOR  case-insensitive substring matched against
 *                         "vendor name" (e.g. "intel", "nvidia", "amd",
 *                         "iris", "rtx").  Empty string disables the filter.
 *   OPENCL_DEVICE_INDEX   index within the (filtered) GPU device list.
 *                         Defaults to 0.
 *
 * All GPU devices found are logged to stderr with their index so the caller
 * can see what is available and pick the right one.
 */
static cl_device_id pick_device(cl_platform_id *platform_out)
{
    cl_uint nplat = 0;
    cl_platform_id platforms[MAX_PLATFORMS];
    cl_device_id gpu_devices[MAX_CANDIDATES];
    cl_platform_id gpu_platforms[MAX_CANDIDATES];
    cl_uint ngpu = 0;
    cl_device_id all_devices[MAX_CANDIDATES];
    cl_platform_id all_platforms[MAX_CANDIDATES];
    cl_uint nall = 0;
    cl_device_id *candidates;
    cl_platform_id *candidate_platforms;
    cl_uint ncandidates;
    const char *filter = getenv("OPENCL_DEVICE_VENDOR");
    const char *index_env = getenv("OPENCL_DEVICE_INDEX");
    long requested_index = 0;
    long matched = 0;
    cl_device_id device = NULL;
    cl_uint i, j;

    if (filter != NULL && filter[0] == '\0') {
        filter = NULL;
    }
    if (index_env != NULL) {
        requested_index = strtol(index_env, NULL, 10);
        if (requested_index < 0) {
            requested_index = 0;
        }
    }

    clGetPlatformIDs(MAX_PLATFORMS, platforms, &nplat);
    if (nplat > MAX_PLATFORMS) {
        nplat = MAX_PLATFORMS;
    }

    /* Enumerate GPU devices first, then all devices as a fallback. */
    for (i = 0; i < nplat; ++i) {
        cl_uint ndev = 0;
        cl_device_id devices[MAX_DEVICES_PER_PLATFORM];
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU,
                           MAX_DEVICES_PER_PLATFORM, devices, &ndev) == CL_SUCCESS) {
            if (ndev > MAX_DEVICES_PER_PLATFORM) {
                ndev = MAX_DEVICES_PER_PLATFORM;
            }
            for (j = 0; j < ndev && ngpu < MAX_CANDIDATES; ++j) {
                gpu_devices[ngpu] = devices[j];
                gpu_platforms[ngpu] = platforms[i];
                ++ngpu;
            }
        }
    }
    for (i = 0; i < nplat; ++i) {
        cl_uint ndev = 0;
        cl_device_id devices[MAX_DEVICES_PER_PLATFORM];
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL,
                           MAX_DEVICES_PER_PLATFORM, devices, &ndev) == CL_SUCCESS) {
            if (ndev > MAX_DEVICES_PER_PLATFORM) {
                ndev = MAX_DEVICES_PER_PLATFORM;
            }
            for (j = 0; j < ndev && nall < MAX_CANDIDATES; ++j) {
                all_devices[nall] = devices[j];
                all_platforms[nall] = platforms[i];
                ++nall;
            }
        }
    }

    candidates = gpu_devices;
    candidate_platforms = gpu_platforms;
    ncandidates = ngpu;
    if (ncandidates == 0) {
        candidates = all_devices;
        candidate_platforms = all_platforms;
        ncandidates = nall;
    }

    fprintf(stderr, "[opencl_vit] %u OpenCL device(s) available:\n", ncandidates);
    for (i = 0; i < ncandidates; ++i) {
        char vendor[256];
        char name[256];
        device_identity(candidates[i], vendor, sizeof(vendor), name, sizeof(name));
        fprintf(stderr, "[opencl_vit]   [%u] %s / %s\n", i, vendor, name);
    }

    for (i = 0; i < ncandidates && device == NULL; ++i) {
        if (device_matches(candidates[i], filter)) {
            if (matched == requested_index) {
                device = candidates[i];
                *platform_out = candidate_platforms[i];
            }
            ++matched;
        }
    }

    if (device == NULL) {
        fprintf(stderr,
                "[opencl_vit] no device matches OPENCL_DEVICE_VENDOR=\"%s\" "
                "OPENCL_DEVICE_INDEX=%ld\n",
                filter != NULL ? filter : "", requested_index);
        return NULL;
    }

    {
        char vendor[256];
        char name[256];
        device_identity(device, vendor, sizeof(vendor), name, sizeof(name));
        fprintf(stderr, "[opencl_vit] selected device: %s / %s\n", vendor, name);
    }
    return device;
}

static void build_layout(GpuVit *gpu)
{
    GpuCfg *c = &gpu->cfg;
    Layout *lo = &gpu->layout;
    size_t cur = 0;
    int i;

    memset(lo, 0, sizeof(*lo));

    lo->patch_w = cur; cur += (size_t)c->PD * c->D;
    lo->patch_b = cur; cur += (size_t)c->D;
    lo->cls     = cur; cur += (size_t)c->D;
    lo->pos     = cur; cur += (size_t)c->S * c->D;

    for (i = 0; i < c->L; ++i) {
        lo->ln1_g[i] = cur; cur += (size_t)c->D;
        lo->ln1_b[i] = cur; cur += (size_t)c->D;
        lo->wq[i]    = cur; cur += (size_t)c->D * c->D;
        lo->wk[i]    = cur; cur += (size_t)c->D * c->D;
        lo->wv[i]    = cur; cur += (size_t)c->D * c->D;
        lo->wo[i]    = cur; cur += (size_t)c->D * c->D;
        lo->bq[i]    = cur; cur += (size_t)c->D;
        lo->bk[i]    = cur; cur += (size_t)c->D;
        lo->bv[i]    = cur; cur += (size_t)c->D;
        lo->bo[i]    = cur; cur += (size_t)c->D;
        lo->ln2_g[i] = cur; cur += (size_t)c->D;
        lo->ln2_b[i] = cur; cur += (size_t)c->D;
        lo->wi[i]    = cur; cur += (size_t)c->D * c->H;
        lo->bi[i]    = cur; cur += (size_t)c->H;
        lo->wo2[i]   = cur; cur += (size_t)c->H * c->D;
        lo->bo2[i]   = cur; cur += (size_t)c->D;
    }

    lo->class_w = cur; cur += (size_t)c->D * c->C;
    lo->class_b = cur; cur += (size_t)c->C;
    lo->total = cur;
}

static void pack_params(const VisionTransformer *model, const GpuCfg *c,
                        const Layout *lo, float *host)
{
    PatchEmbedding *pe = vision_transformer_patch_embedding_mut((VisionTransformer *)model);
    int l;

    memcpy(host + lo->patch_w, patch_embedding_weights_mut(pe), sizeof(float) * c->PD * c->D);
    memcpy(host + lo->patch_b, patch_embedding_bias_mut(pe), sizeof(float) * c->D);
    memcpy(host + lo->cls, vision_transformer_cls_token_data_mut((VisionTransformer *)model),
           sizeof(float) * c->D);
    memcpy(host + lo->pos, vision_transformer_position_embedding_data_mut((VisionTransformer *)model),
           sizeof(float) * c->S * c->D);

    for (l = 0; l < c->L; ++l) {
        TransformerEncoder *block = vision_transformer_encoder_block_mut((VisionTransformer *)model, (size_t)l);
        LayerNorm *ln1 = transformer_encoder_attention_norm_mut(block);
        LayerNorm *ln2 = transformer_encoder_mlp_norm_mut(block);
        MultiHeadAttention *mha = transformer_encoder_attention_mut(block);
        MlpBlock *mlp = transformer_encoder_mlp_mut(block);

        memcpy(host + lo->ln1_g[l], layer_norm_gamma_mut(ln1), sizeof(float) * c->D);
        memcpy(host + lo->ln1_b[l], layer_norm_beta_mut(ln1), sizeof(float) * c->D);
        memcpy(host + lo->wq[l], multi_head_attention_query_weights_mut(mha), sizeof(float) * c->D * c->D);
        memcpy(host + lo->wk[l], multi_head_attention_key_weights_mut(mha), sizeof(float) * c->D * c->D);
        memcpy(host + lo->wv[l], multi_head_attention_value_weights_mut(mha), sizeof(float) * c->D * c->D);
        memcpy(host + lo->wo[l], multi_head_attention_output_weights_mut(mha), sizeof(float) * c->D * c->D);
        memcpy(host + lo->bq[l], multi_head_attention_query_bias_mut(mha), sizeof(float) * c->D);
        memcpy(host + lo->bk[l], multi_head_attention_key_bias_mut(mha), sizeof(float) * c->D);
        memcpy(host + lo->bv[l], multi_head_attention_value_bias_mut(mha), sizeof(float) * c->D);
        memcpy(host + lo->bo[l], multi_head_attention_output_bias_mut(mha), sizeof(float) * c->D);
        memcpy(host + lo->ln2_g[l], layer_norm_gamma_mut(ln2), sizeof(float) * c->D);
        memcpy(host + lo->ln2_b[l], layer_norm_beta_mut(ln2), sizeof(float) * c->D);
        memcpy(host + lo->wi[l], mlp_input_weights_mut(mlp), sizeof(float) * c->D * c->H);
        memcpy(host + lo->bi[l], mlp_input_bias_mut(mlp), sizeof(float) * c->H);
        memcpy(host + lo->wo2[l], mlp_output_weights_mut(mlp), sizeof(float) * c->H * c->D);
        memcpy(host + lo->bo2[l], mlp_output_bias_mut(mlp), sizeof(float) * c->D);
    }

    memcpy(host + lo->class_w, vision_transformer_classifier_weight_mut((VisionTransformer *)model),
           sizeof(float) * c->D * c->C);
    memcpy(host + lo->class_b, vision_transformer_classifier_bias_mut((VisionTransformer *)model),
           sizeof(float) * c->C);
}

static void unpack_params(const float *host, const GpuCfg *c, const Layout *lo,
                          VisionTransformer *model)
{
    PatchEmbedding *pe = vision_transformer_patch_embedding_mut(model);
    int l;

    memcpy(patch_embedding_weights_mut(pe), host + lo->patch_w, sizeof(float) * c->PD * c->D);
    memcpy(patch_embedding_bias_mut(pe), host + lo->patch_b, sizeof(float) * c->D);
    memcpy(vision_transformer_cls_token_data_mut(model), host + lo->cls, sizeof(float) * c->D);
    memcpy(vision_transformer_position_embedding_data_mut(model), host + lo->pos,
           sizeof(float) * c->S * c->D);

    for (l = 0; l < c->L; ++l) {
        TransformerEncoder *block = vision_transformer_encoder_block_mut(model, (size_t)l);
        LayerNorm *ln1 = transformer_encoder_attention_norm_mut(block);
        LayerNorm *ln2 = transformer_encoder_mlp_norm_mut(block);
        MultiHeadAttention *mha = transformer_encoder_attention_mut(block);
        MlpBlock *mlp = transformer_encoder_mlp_mut(block);

        memcpy(layer_norm_gamma_mut(ln1), host + lo->ln1_g[l], sizeof(float) * c->D);
        memcpy(layer_norm_beta_mut(ln1), host + lo->ln1_b[l], sizeof(float) * c->D);
        memcpy(multi_head_attention_query_weights_mut(mha), host + lo->wq[l], sizeof(float) * c->D * c->D);
        memcpy(multi_head_attention_key_weights_mut(mha), host + lo->wk[l], sizeof(float) * c->D * c->D);
        memcpy(multi_head_attention_value_weights_mut(mha), host + lo->wv[l], sizeof(float) * c->D * c->D);
        memcpy(multi_head_attention_output_weights_mut(mha), host + lo->wo[l], sizeof(float) * c->D * c->D);
        memcpy(multi_head_attention_query_bias_mut(mha), host + lo->bq[l], sizeof(float) * c->D);
        memcpy(multi_head_attention_key_bias_mut(mha), host + lo->bk[l], sizeof(float) * c->D);
        memcpy(multi_head_attention_value_bias_mut(mha), host + lo->bv[l], sizeof(float) * c->D);
        memcpy(multi_head_attention_output_bias_mut(mha), host + lo->bo[l], sizeof(float) * c->D);
        memcpy(layer_norm_gamma_mut(ln2), host + lo->ln2_g[l], sizeof(float) * c->D);
        memcpy(layer_norm_beta_mut(ln2), host + lo->ln2_b[l], sizeof(float) * c->D);
        memcpy(mlp_input_weights_mut(mlp), host + lo->wi[l], sizeof(float) * c->D * c->H);
        memcpy(mlp_input_bias_mut(mlp), host + lo->bi[l], sizeof(float) * c->H);
        memcpy(mlp_output_weights_mut(mlp), host + lo->wo2[l], sizeof(float) * c->H * c->D);
        memcpy(mlp_output_bias_mut(mlp), host + lo->bo2[l], sizeof(float) * c->D);
    }

    memcpy(vision_transformer_classifier_weight_mut(model), host + lo->class_w,
           sizeof(float) * c->D * c->C);
    memcpy(vision_transformer_classifier_bias_mut(model), host + lo->class_b,
           sizeof(float) * c->C);
}

/* ------------------------------------------------------------------------- */

GpuVit *gpu_vit_create(const VisionTransformer *source, size_t batch_size)
{
    GpuVit *gpu;
    PatchEmbedding *pe;
    TransformerEncoder *block0;
    MultiHeadAttention *mha;
    MlpBlock *mlp;
    cl_platform_id platform = NULL;
    cl_device_id device;
    cl_int err;
    char *src = NULL;
    size_t src_len = 0;
    char options[512];
    int l;

    if (source == NULL || batch_size == 0) {
        return NULL;
    }

    device = pick_device(&platform);
    if (device == NULL) {
        return NULL;
    }

    gpu = (GpuVit *)calloc(1, sizeof(*gpu));
    if (gpu == NULL) {
        return NULL;
    }
    gpu->batch = (int)batch_size;

    pe = vision_transformer_patch_embedding_mut((VisionTransformer *)source);
    block0 = vision_transformer_encoder_block_mut((VisionTransformer *)source, 0);
    mha = transformer_encoder_attention_mut(block0);
    mlp = transformer_encoder_mlp_mut(block0);

    gpu->cfg.D = (int)patch_embedding_embedding_dimension(pe);
    gpu->cfg.P = (int)patch_embedding_num_patches(pe);
    gpu->cfg.PD = (int)patch_embedding_patch_dimension(pe);
    gpu->cfg.S = gpu->cfg.P + 1;
    gpu->cfg.C = (int)vision_transformer_number_of_classes(source);
    gpu->cfg.L = (int)vision_transformer_number_of_blocks(source);
    gpu->cfg.heads = (int)multi_head_attention_number_of_heads(mha);
    gpu->cfg.hdim = gpu->cfg.D / gpu->cfg.heads;
    gpu->cfg.H = (int)mlp_hidden_dimension(mlp);
    gpu->cfg.img_h = (int)patch_embedding_image_height(pe);
    gpu->cfg.img_w = (int)patch_embedding_image_width(pe);
    gpu->cfg.ch = (int)patch_embedding_channels(pe);
    gpu->cfg.patch = (int)patch_embedding_patch_size(pe);
    gpu->cfg.pr = (int)patch_embedding_patches_per_row(pe);
    gpu->cfg.pc = (int)patch_embedding_patches_per_column(pe);

    if (gpu->cfg.L > MAX_BLOCKS) {
        free(gpu);
        return NULL;
    }

    build_layout(gpu);

    gpu->ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) { fail(gpu, "clCreateContext", err); goto error; }
    gpu->queue = clCreateCommandQueue(gpu->ctx, device, 0, &err);
    if (err != CL_SUCCESS) { fail(gpu, "clCreateCommandQueue", err); goto error; }

    {
        const char *path = getenv("OPENCL_VIT_KERNELS");
        if (path == NULL || path[0] == '\0') {
            path = "src/opencl_vit_kernels.cl";
        }
        if (read_file(path, &src, &src_len) != 0) {
            fail(gpu, "cannot read kernel source (set OPENCL_VIT_KERNELS)", 0);
            goto error;
        }
    }

    snprintf(options, sizeof(options),
             "-D EMBED_D=%d -D HEADS=%d -D HEAD_DIM=%d -D MLP_HIDDEN=%d "
             "-D NUM_CLASSES=%d -D SEQ=%d -D NUM_PATCHES=%d -D PATCH_DIM=%d "
             "-D IMG_H=%d -D IMG_W=%d -D CH=%d -D PATCH=%d -D PR=%d -D PC=%d "
             "-cl-std=CL1.2 -cl-fast-relaxed-math",
             gpu->cfg.D, gpu->cfg.heads, gpu->cfg.hdim, gpu->cfg.H,
             gpu->cfg.C, gpu->cfg.S, gpu->cfg.P, gpu->cfg.PD,
             gpu->cfg.img_h, gpu->cfg.img_w, gpu->cfg.ch, gpu->cfg.patch,
             gpu->cfg.pr, gpu->cfg.pc);

    gpu->program = clCreateProgramWithSource(gpu->ctx, 1, (const char **)&src,
                                             &src_len, &err);
    if (err != CL_SUCCESS) { fail(gpu, "clCreateProgramWithSource", err); goto error; }
    err = clBuildProgram(gpu->program, 1, &device, options, NULL, NULL);
    if (err != CL_SUCCESS) {
        char logbuf[8192];
        size_t used = 0;
        clGetProgramBuildInfo(gpu->program, device, CL_PROGRAM_BUILD_LOG,
                              sizeof(logbuf), logbuf, &used);
        if (used >= sizeof(logbuf)) {
            used = sizeof(logbuf) - 1;
        }
        logbuf[used] = '\0';
        fprintf(stderr, "[opencl_vit] kernel build log:\n%s\n", logbuf);
        snprintf(gpu->error, sizeof(gpu->error), "kernel build failed");
        goto error;
    }

#define LOAD_KERNEL(name)                                                   \
    do {                                                                    \
        gpu->k_##name = clCreateKernel(gpu->program, #name, &err);          \
        if (err != CL_SUCCESS) { fail(gpu, "clCreateKernel " #name, err); goto error; } \
    } while (0)

    LOAD_KERNEL(patch_fwd);
    LOAD_KERNEL(patch_bwd);
    LOAD_KERNEL(cls_pos_fwd);
    LOAD_KERNEL(cls_pos_bwd_grad);
    LOAD_KERNEL(cls_pos_bwd_patch);
    LOAD_KERNEL(gemm_bias);
    LOAD_KERNEL(gemm_bwd_dx);
    LOAD_KERNEL(gemm_bwd_dw);
    LOAD_KERNEL(colsum);
    LOAD_KERNEL(colsum_mul);
    LOAD_KERNEL(gelu_fwd);
    LOAD_KERNEL(gelu_bwd);
    LOAD_KERNEL(ln_fwd);
    LOAD_KERNEL(ln_bwd);
    LOAD_KERNEL(attn_fwd);
    LOAD_KERNEL(attn_bwd_scores);
    LOAD_KERNEL(attn_bwd_dv);
    LOAD_KERNEL(attn_bwd_dq);
    LOAD_KERNEL(attn_bwd_dk);
    LOAD_KERNEL(gather_cls);
    LOAD_KERNEL(scatter_cls);
    LOAD_KERNEL(softmax_ce);
    LOAD_KERNEL(sgd_update);
    LOAD_KERNEL(add);
    LOAD_KERNEL(add_inplace);
    LOAD_KERNEL(zero);
#undef LOAD_KERNEL

    gpu->params = mkbuf(gpu->ctx, gpu->layout.total * sizeof(float), &err);
    if (err != CL_SUCCESS) { fail(gpu, "params", err); goto error; }
    gpu->grads = mkbuf(gpu->ctx, gpu->layout.total * sizeof(float), &err);
    if (err != CL_SUCCESS) { fail(gpu, "grads", err); goto error; }
    gpu->velocity = mkbuf(gpu->ctx, gpu->layout.total * sizeof(float), &err);
    if (err != CL_SUCCESS) { fail(gpu, "velocity", err); goto error; }
    {
        float *zero = (float *)calloc(gpu->layout.total, sizeof(float));
        if (zero == NULL) { fail(gpu, "velocity zero alloc", 0); goto error; }
        err = clEnqueueWriteBuffer(gpu->queue, gpu->velocity, CL_TRUE, 0,
                                   gpu->layout.total * sizeof(float), zero,
                                   0, NULL, NULL);
        free(zero);
        if (err != CL_SUCCESS) { fail(gpu, "zero velocity", err); goto error; }
    }

    /* Parameter sub-buffers. */
    {
        Layout *lo = &gpu->layout;
        gpu->PW = subbuf(gpu->params, lo->patch_w * sizeof(float), (size_t)gpu->cfg.PD * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "PW", err); goto error; }
        gpu->PB = subbuf(gpu->params, lo->patch_b * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "PB", err); goto error; }
        gpu->CLS = subbuf(gpu->params, lo->cls * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "CLS", err); goto error; }
        gpu->POS = subbuf(gpu->params, lo->pos * sizeof(float), (size_t)gpu->cfg.S * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "POS", err); goto error; }
        gpu->CW = subbuf(gpu->params, lo->class_w * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.C * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "CW", err); goto error; }
        gpu->CB = subbuf(gpu->params, lo->class_b * sizeof(float), (size_t)gpu->cfg.C * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "CB", err); goto error; }

        gpu->GPW = subbuf(gpu->grads, lo->patch_w * sizeof(float), (size_t)gpu->cfg.PD * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GPW", err); goto error; }
        gpu->GPB = subbuf(gpu->grads, lo->patch_b * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GPB", err); goto error; }
        gpu->GCLS = subbuf(gpu->grads, lo->cls * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GCLS", err); goto error; }
        gpu->GPOS = subbuf(gpu->grads, lo->pos * sizeof(float), (size_t)gpu->cfg.S * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GPOS", err); goto error; }
        gpu->GCW = subbuf(gpu->grads, lo->class_w * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.C * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GCW", err); goto error; }
        gpu->GCB = subbuf(gpu->grads, lo->class_b * sizeof(float), (size_t)gpu->cfg.C * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "GCB", err); goto error; }

        for (l = 0; l < gpu->cfg.L; ++l) {
            BlockBufs *pb = &gpu->P[l];
            BlockBufs *gb = &gpu->G[l];
            pb->ln1g = subbuf(gpu->params, lo->ln1_g[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "ln1g", err); goto error; }
            pb->ln1b = subbuf(gpu->params, lo->ln1_b[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "ln1b", err); goto error; }
            pb->wq = subbuf(gpu->params, lo->wq[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wq", err); goto error; }
            pb->wk = subbuf(gpu->params, lo->wk[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wk", err); goto error; }
            pb->wv = subbuf(gpu->params, lo->wv[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wv", err); goto error; }
            pb->wo = subbuf(gpu->params, lo->wo[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wo", err); goto error; }
            pb->bq = subbuf(gpu->params, lo->bq[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bq", err); goto error; }
            pb->bk = subbuf(gpu->params, lo->bk[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bk", err); goto error; }
            pb->bv = subbuf(gpu->params, lo->bv[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bv", err); goto error; }
            pb->bo = subbuf(gpu->params, lo->bo[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bo", err); goto error; }
            pb->ln2g = subbuf(gpu->params, lo->ln2_g[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "ln2g", err); goto error; }
            pb->ln2b = subbuf(gpu->params, lo->ln2_b[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "ln2b", err); goto error; }
            pb->wi = subbuf(gpu->params, lo->wi[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.H * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wi", err); goto error; }
            pb->bi = subbuf(gpu->params, lo->bi[l] * sizeof(float), (size_t)gpu->cfg.H * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bi", err); goto error; }
            pb->wo2 = subbuf(gpu->params, lo->wo2[l] * sizeof(float), (size_t)gpu->cfg.H * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "wo2", err); goto error; }
            pb->bo2 = subbuf(gpu->params, lo->bo2[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "bo2", err); goto error; }

            gb->ln1g = subbuf(gpu->grads, lo->ln1_g[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gln1g", err); goto error; }
            gb->ln1b = subbuf(gpu->grads, lo->ln1_b[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gln1b", err); goto error; }
            gb->wq = subbuf(gpu->grads, lo->wq[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwq", err); goto error; }
            gb->wk = subbuf(gpu->grads, lo->wk[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwk", err); goto error; }
            gb->wv = subbuf(gpu->grads, lo->wv[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwv", err); goto error; }
            gb->wo = subbuf(gpu->grads, lo->wo[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwo", err); goto error; }
            gb->bq = subbuf(gpu->grads, lo->bq[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbq", err); goto error; }
            gb->bk = subbuf(gpu->grads, lo->bk[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbk", err); goto error; }
            gb->bv = subbuf(gpu->grads, lo->bv[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbv", err); goto error; }
            gb->bo = subbuf(gpu->grads, lo->bo[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbo", err); goto error; }
            gb->ln2g = subbuf(gpu->grads, lo->ln2_g[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gln2g", err); goto error; }
            gb->ln2b = subbuf(gpu->grads, lo->ln2_b[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gln2b", err); goto error; }
            gb->wi = subbuf(gpu->grads, lo->wi[l] * sizeof(float), (size_t)gpu->cfg.D * gpu->cfg.H * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwi", err); goto error; }
            gb->bi = subbuf(gpu->grads, lo->bi[l] * sizeof(float), (size_t)gpu->cfg.H * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbi", err); goto error; }
            gb->wo2 = subbuf(gpu->grads, lo->wo2[l] * sizeof(float), (size_t)gpu->cfg.H * gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gwo2", err); goto error; }
            gb->bo2 = subbuf(gpu->grads, lo->bo2[l] * sizeof(float), (size_t)gpu->cfg.D * sizeof(float), &err); if (err != CL_SUCCESS) { fail(gpu, "gbo2", err); goto error; }
        }
    }

    /* Upload initial parameters. */
    {
        float *host = (float *)calloc(gpu->layout.total, sizeof(float));
        if (host == NULL) { fail(gpu, "host alloc", 0); goto error; }
        pack_params(source, &gpu->cfg, &gpu->layout, host);
        err = clEnqueueWriteBuffer(gpu->queue, gpu->params, CL_TRUE, 0,
                                   gpu->layout.total * sizeof(float), host, 0, NULL, NULL);
        free(host);
        if (err != CL_SUCCESS) { fail(gpu, "write params", err); goto error; }
    }

    /* Workspace buffers. */
#define BUFFER(field, bytes)                                                  \
    do { gpu->field = mkbuf(gpu->ctx, (bytes), &err); if (err != CL_SUCCESS) { fail(gpu, #field, err); goto error; } } while (0)

    {
        size_t n_img = (size_t)batch_size * gpu->cfg.img_h * gpu->cfg.img_w * gpu->cfg.ch;
        size_t n_seq = (size_t)batch_size * gpu->cfg.S * gpu->cfg.D;
        size_t n_pat = (size_t)batch_size * gpu->cfg.P * gpu->cfg.D;
        size_t n_hid = (size_t)batch_size * gpu->cfg.S * gpu->cfg.H;
        size_t n_prob = (size_t)batch_size * gpu->cfg.heads * gpu->cfg.S * gpu->cfg.S;
        size_t n_feat = (size_t)batch_size * gpu->cfg.D;

        BUFFER(img, n_img * sizeof(float));
        BUFFER(labels, (size_t)batch_size * sizeof(int));
        BUFFER(logits, (size_t)batch_size * gpu->cfg.C * sizeof(float));
        BUFFER(sample_loss, (size_t)batch_size * sizeof(float));
        BUFFER(dlogits, (size_t)batch_size * gpu->cfg.C * sizeof(float));
        BUFFER(patches, n_pat * sizeof(float));
        BUFFER(dpatches, n_pat * sizeof(float));
        BUFFER(final_tokens, n_seq * sizeof(float));
        BUFFER(feature, n_feat * sizeof(float));
        BUFFER(dfeature, n_feat * sizeof(float));

        BUFFER(Q, n_seq * sizeof(float));
        BUFFER(K, n_seq * sizeof(float));
        BUFFER(V, n_seq * sizeof(float));
        BUFFER(context, n_seq * sizeof(float));
        BUFFER(prob_scratch, n_prob * sizeof(float));
        BUFFER(score_grad, n_prob * sizeof(float));
        BUFFER(dQ, n_seq * sizeof(float));
        BUFFER(dK, n_seq * sizeof(float));
        BUFFER(dV, n_seq * sizeof(float));
        BUFFER(dcontext, n_seq * sizeof(float));
        BUFFER(attn_out, n_seq * sizeof(float));
        BUFFER(mlp_out, n_seq * sizeof(float));
        BUFFER(dres1, n_seq * sizeof(float));
        BUFFER(dln1, n_seq * sizeof(float));
        BUFFER(dln2, n_seq * sizeof(float));
        BUFFER(dhlin, n_hid * sizeof(float));
        BUFFER(dh, n_hid * sizeof(float));
        BUFFER(norm, n_seq * sizeof(float));
        BUFFER(dout, n_seq * sizeof(float));
        BUFFER(din, n_seq * sizeof(float));

        for (l = 0; l < gpu->cfg.L; ++l) {
            BUFFER(block_input[l], n_seq * sizeof(float));
            BUFFER(ln1[l], n_seq * sizeof(float));
            BUFFER(prob[l], n_prob * sizeof(float));
            BUFFER(res1[l], n_seq * sizeof(float));
            BUFFER(ln2[l], n_seq * sizeof(float));
            BUFFER(hidden[l], n_hid * sizeof(float));
            BUFFER(hidden_act[l], n_hid * sizeof(float));
        }
    }
#undef BUFFER

    free(src);
    return gpu;

error:
    free(src);
    gpu_vit_free(gpu);
    return NULL;
}

void gpu_vit_set_optimizer(GpuVit *gpu, float momentum, float weight_decay)
{
    if (gpu != NULL) {
        gpu->momentum = momentum;
        gpu->weight_decay = weight_decay;
    }
}

/* ------------------------------------------------------------------------- */

static int launch(GpuVit *gpu, cl_kernel k, int dim, size_t g0, size_t g1, size_t g2)
{
    size_t gws[3] = {g0, g1, g2};
    cl_int err = clEnqueueNDRangeKernel(gpu->queue, k, (cl_uint)dim, NULL, gws, NULL, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        return fail(gpu, "clEnqueueNDRangeKernel", err);
    }
    return 0;
}

static int argm(GpuVit *gpu, cl_kernel k, cl_uint i, cl_mem m)
{
    cl_int err = clSetKernelArg(k, i, sizeof(m), &m);
    return err == CL_SUCCESS ? 0 : fail(gpu, "clSetKernelArg(mem)", err);
}

static int argi(GpuVit *gpu, cl_kernel k, cl_uint i, int v)
{
    cl_int err = clSetKernelArg(k, i, sizeof(v), &v);
    return err == CL_SUCCESS ? 0 : fail(gpu, "clSetKernelArg(int)", err);
}

static int argf(GpuVit *gpu, cl_kernel k, cl_uint i, float v)
{
    cl_int err = clSetKernelArg(k, i, sizeof(v), &v);
    return err == CL_SUCCESS ? 0 : fail(gpu, "clSetKernelArg(float)", err);
}

static int gemm(GpuVit *gpu, cl_mem X, cl_mem W, cl_mem B, cl_mem Y, int M, int N, int K)
{
    cl_kernel k = gpu->k_gemm_bias;
    if (argm(gpu, k, 0, X) || argm(gpu, k, 1, W) || argm(gpu, k, 2, B) || argm(gpu, k, 3, Y) ||
        argi(gpu, k, 4, M) || argi(gpu, k, 5, N) || argi(gpu, k, 6, K)) {
        return -1;
    }
    return launch(gpu, k, 2, (size_t)M, (size_t)N, 1);
}

static int gemm_dx(GpuVit *gpu, cl_mem dY, cl_mem W, cl_mem dX, int M, int N, int K)
{
    cl_kernel k = gpu->k_gemm_bwd_dx;
    if (argm(gpu, k, 0, dY) || argm(gpu, k, 1, W) || argm(gpu, k, 2, dX) ||
        argi(gpu, k, 3, M) || argi(gpu, k, 4, N) || argi(gpu, k, 5, K)) {
        return -1;
    }
    return launch(gpu, k, 2, (size_t)M, (size_t)K, 1);
}

static int gemm_dw(GpuVit *gpu, cl_mem X, cl_mem dY, cl_mem dW, int M, int N, int K)
{
    cl_kernel k = gpu->k_gemm_bwd_dw;
    if (argm(gpu, k, 0, X) || argm(gpu, k, 1, dY) || argm(gpu, k, 2, dW) ||
        argi(gpu, k, 3, M) || argi(gpu, k, 4, N) || argi(gpu, k, 5, K)) {
        return -1;
    }
    return launch(gpu, k, 2, (size_t)K, (size_t)N, 1);
}

static int colsum(GpuVit *gpu, cl_mem M_, cl_mem out, int rows, int cols)
{
    cl_kernel k = gpu->k_colsum;
    if (argm(gpu, k, 0, M_) || argm(gpu, k, 1, out) ||
        argi(gpu, k, 2, rows) || argi(gpu, k, 3, cols)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)cols, 1, 1);
}

static int colsum_mul(GpuVit *gpu, cl_mem X, cl_mem Y, cl_mem out, int rows, int cols)
{
    cl_kernel k = gpu->k_colsum_mul;
    if (argm(gpu, k, 0, X) || argm(gpu, k, 1, Y) || argm(gpu, k, 2, out) ||
        argi(gpu, k, 3, rows) || argi(gpu, k, 4, cols)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)cols, 1, 1);
}

static int gelu_fwd(GpuVit *gpu, cl_mem in, cl_mem out, int n)
{
    cl_kernel k = gpu->k_gelu_fwd;
    if (argm(gpu, k, 0, in) || argm(gpu, k, 1, out) || argi(gpu, k, 2, n)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)n, 1, 1);
}

static int gelu_bwd(GpuVit *gpu, cl_mem og, cl_mem in, cl_mem ig, int n)
{
    cl_kernel k = gpu->k_gelu_bwd;
    if (argm(gpu, k, 0, og) || argm(gpu, k, 1, in) || argm(gpu, k, 2, ig) || argi(gpu, k, 3, n)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)n, 1, 1);
}

static int ln_fwd(GpuVit *gpu, cl_mem in, cl_mem g, cl_mem b, cl_mem out, cl_mem norm, int rows)
{
    cl_kernel k = gpu->k_ln_fwd;
    if (argm(gpu, k, 0, in) || argm(gpu, k, 1, g) || argm(gpu, k, 2, b) ||
        argm(gpu, k, 3, out) || argm(gpu, k, 4, norm) || argi(gpu, k, 5, rows)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)rows, 1, 1);
}

static int ln_bwd(GpuVit *gpu, cl_mem in, cl_mem dy, cl_mem g, cl_mem dx, cl_mem norm, int rows)
{
    cl_kernel k = gpu->k_ln_bwd;
    if (argm(gpu, k, 0, in) || argm(gpu, k, 1, dy) || argm(gpu, k, 2, g) ||
        argm(gpu, k, 3, dx) || argm(gpu, k, 4, norm) || argi(gpu, k, 5, rows)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)rows, 1, 1);
}

static int attn_fwd(GpuVit *gpu, cl_mem Q, cl_mem K, cl_mem V, cl_mem P, cl_mem ctx, int batch)
{
    cl_kernel k = gpu->k_attn_fwd;
    if (argm(gpu, k, 0, Q) || argm(gpu, k, 1, K) || argm(gpu, k, 2, V) ||
        argm(gpu, k, 3, P) || argm(gpu, k, 4, ctx) || argi(gpu, k, 5, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.heads * gpu->cfg.S, 1, 1);
}

static int attn_bwd_scores(GpuVit *gpu, cl_mem dc, cl_mem V, cl_mem P, cl_mem sg, int batch)
{
    cl_kernel k = gpu->k_attn_bwd_scores;
    if (argm(gpu, k, 0, dc) || argm(gpu, k, 1, V) || argm(gpu, k, 2, P) ||
        argm(gpu, k, 3, sg) || argi(gpu, k, 4, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.heads * gpu->cfg.S, 1, 1);
}

static int attn_bwd_dv(GpuVit *gpu, cl_mem P, cl_mem dc, cl_mem dV, int batch)
{
    cl_kernel k = gpu->k_attn_bwd_dv;
    if (argm(gpu, k, 0, P) || argm(gpu, k, 1, dc) || argm(gpu, k, 2, dV) || argi(gpu, k, 3, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.heads * gpu->cfg.S * gpu->cfg.hdim, 1, 1);
}

static int attn_bwd_dq(GpuVit *gpu, cl_mem sg, cl_mem K, cl_mem dQ, int batch)
{
    cl_kernel k = gpu->k_attn_bwd_dq;
    if (argm(gpu, k, 0, sg) || argm(gpu, k, 1, K) || argm(gpu, k, 2, dQ) || argi(gpu, k, 3, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.heads * gpu->cfg.S * gpu->cfg.hdim, 1, 1);
}

static int attn_bwd_dk(GpuVit *gpu, cl_mem sg, cl_mem Q, cl_mem dK, int batch)
{
    cl_kernel k = gpu->k_attn_bwd_dk;
    if (argm(gpu, k, 0, sg) || argm(gpu, k, 1, Q) || argm(gpu, k, 2, dK) || argi(gpu, k, 3, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.heads * gpu->cfg.S * gpu->cfg.hdim, 1, 1);
}

static int addk(GpuVit *gpu, cl_mem a, cl_mem b, cl_mem out, int n)
{
    cl_kernel k = gpu->k_add;
    if (argm(gpu, k, 0, a) || argm(gpu, k, 1, b) || argm(gpu, k, 2, out) || argi(gpu, k, 3, n)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)n, 1, 1);
}

static int addi(GpuVit *gpu, cl_mem a, cl_mem b, int n)
{
    cl_kernel k = gpu->k_add_inplace;
    if (argm(gpu, k, 0, a) || argm(gpu, k, 1, b) || argi(gpu, k, 2, n)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)n, 1, 1);
}

static int zerok(GpuVit *gpu, cl_mem a, int n)
{
    cl_kernel k = gpu->k_zero;
    if (argm(gpu, k, 0, a) || argi(gpu, k, 1, n)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)n, 1, 1);
}

static int gather_cls(GpuVit *gpu, cl_mem tokens, cl_mem feat, int batch)
{
    cl_kernel k = gpu->k_gather_cls;
    if (argm(gpu, k, 0, tokens) || argm(gpu, k, 1, feat) || argi(gpu, k, 2, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.D, 1, 1);
}

static int scatter_cls(GpuVit *gpu, cl_mem dfeat, cl_mem dtokens, int batch)
{
    cl_kernel k = gpu->k_scatter_cls;
    if (argm(gpu, k, 0, dfeat) || argm(gpu, k, 1, dtokens) || argi(gpu, k, 2, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.D, 1, 1);
}

static int patch_fwd(GpuVit *gpu, int batch)
{
    cl_kernel k = gpu->k_patch_fwd;
    if (argm(gpu, k, 0, gpu->img) || argm(gpu, k, 1, gpu->PW) ||
        argm(gpu, k, 2, gpu->PB) || argm(gpu, k, 3, gpu->patches) || argi(gpu, k, 4, batch)) {
        return -1;
    }
    return launch(gpu, k, 3, (size_t)batch, (size_t)gpu->cfg.P, (size_t)gpu->cfg.D);
}

static int patch_bwd(GpuVit *gpu, int batch)
{
    cl_kernel k = gpu->k_patch_bwd;
    if (argm(gpu, k, 0, gpu->img) || argm(gpu, k, 1, gpu->dpatches) ||
        argm(gpu, k, 2, gpu->GPW) || argi(gpu, k, 3, batch)) {
        return -1;
    }
    return launch(gpu, k, 2, (size_t)gpu->cfg.PD, (size_t)gpu->cfg.D, 1);
}

static int cls_pos_fwd(GpuVit *gpu, int batch)
{
    cl_kernel k = gpu->k_cls_pos_fwd;
    if (argm(gpu, k, 0, gpu->patches) || argm(gpu, k, 1, gpu->CLS) ||
        argm(gpu, k, 2, gpu->POS) || argm(gpu, k, 3, gpu->block_input[0]) ||
        argi(gpu, k, 4, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch * gpu->cfg.S * gpu->cfg.D, 1, 1);
}

static int cls_pos_bwd(GpuVit *gpu, cl_mem dY, int batch)
{
    cl_kernel kg = gpu->k_cls_pos_bwd_grad;
    cl_kernel kp = gpu->k_cls_pos_bwd_patch;
    if (argm(gpu, kg, 0, dY) || argm(gpu, kg, 1, gpu->GCLS) ||
        argm(gpu, kg, 2, gpu->GPOS) || argi(gpu, kg, 3, batch)) {
        return -1;
    }
    if (launch(gpu, kg, 1, (size_t)gpu->cfg.S * gpu->cfg.D, 1, 1)) {
        return -1;
    }
    if (argm(gpu, kp, 0, dY) || argm(gpu, kp, 1, gpu->dpatches) || argi(gpu, kp, 2, batch)) {
        return -1;
    }
    return launch(gpu, kp, 1, (size_t)batch * gpu->cfg.P * gpu->cfg.D, 1, 1);
}

static int softmax_ce(GpuVit *gpu, int batch)
{
    cl_kernel k = gpu->k_softmax_ce;
    if (argm(gpu, k, 0, gpu->logits) || argm(gpu, k, 1, gpu->labels) ||
        argm(gpu, k, 2, gpu->dlogits) || argm(gpu, k, 3, gpu->sample_loss) ||
        argi(gpu, k, 4, batch)) {
        return -1;
    }
    return launch(gpu, k, 1, (size_t)batch, 1, 1);
}

static int sgd_update(GpuVit *gpu, float lr)
{
    cl_kernel k = gpu->k_sgd_update;
    if (argm(gpu, k, 0, gpu->params) || argm(gpu, k, 1, gpu->grads) ||
        argm(gpu, k, 2, gpu->velocity) || argf(gpu, k, 3, lr) ||
        argf(gpu, k, 4, gpu->momentum) ||
        argf(gpu, k, 5, gpu->weight_decay) ||
        argi(gpu, k, 6, (int)gpu->layout.total)) {
        return -1;
    }
    return launch(gpu, k, 1, gpu->layout.total, 1, 1);
}

/* ------------------------------------------------------------------------- */

static int run_forward(GpuVit *gpu, int count)
{
    GpuCfg *c = &gpu->cfg;
    int M = count * c->S;
    int l;

    if (patch_fwd(gpu, count) || cls_pos_fwd(gpu, count)) {
        return -1;
    }

    for (l = 0; l < c->L; ++l) {
        cl_mem input = gpu->block_input[l];
        cl_mem output = (l == c->L - 1) ? gpu->final_tokens : gpu->block_input[l + 1];

        if (ln_fwd(gpu, input, gpu->P[l].ln1g, gpu->P[l].ln1b, gpu->ln1[l], gpu->norm, M) ||
            gemm(gpu, gpu->ln1[l], gpu->P[l].wq, gpu->P[l].bq, gpu->Q, M, c->D, c->D) ||
            gemm(gpu, gpu->ln1[l], gpu->P[l].wk, gpu->P[l].bk, gpu->K, M, c->D, c->D) ||
            gemm(gpu, gpu->ln1[l], gpu->P[l].wv, gpu->P[l].bv, gpu->V, M, c->D, c->D) ||
            attn_fwd(gpu, gpu->Q, gpu->K, gpu->V, gpu->prob[l], gpu->context, count) ||
            gemm(gpu, gpu->context, gpu->P[l].wo, gpu->P[l].bo, gpu->attn_out, M, c->D, c->D) ||
            addk(gpu, input, gpu->attn_out, gpu->res1[l], M * c->D) ||
            ln_fwd(gpu, gpu->res1[l], gpu->P[l].ln2g, gpu->P[l].ln2b, gpu->ln2[l], gpu->norm, M) ||
            gemm(gpu, gpu->ln2[l], gpu->P[l].wi, gpu->P[l].bi, gpu->hidden[l], M, c->H, c->D) ||
            gelu_fwd(gpu, gpu->hidden[l], gpu->hidden_act[l], M * c->H) ||
            gemm(gpu, gpu->hidden_act[l], gpu->P[l].wo2, gpu->P[l].bo2, gpu->mlp_out, M, c->D, c->H) ||
            addk(gpu, gpu->res1[l], gpu->mlp_out, output, M * c->D)) {
            return -1;
        }
    }

    if (gather_cls(gpu, gpu->final_tokens, gpu->feature, count) ||
        gemm(gpu, gpu->feature, gpu->CW, gpu->CB, gpu->logits, count, c->C, c->D)) {
        return -1;
    }
    return 0;
}

static int run_backward(GpuVit *gpu, int count, float lr, float *loss_out, int do_update)
{
    GpuCfg *c = &gpu->cfg;
    int M = count * c->S;
    int l;
    cl_mem dout = gpu->dout;
    cl_mem din = gpu->din;
    cl_mem tmp;

    if (zerok(gpu, gpu->grads, (int)gpu->layout.total) ||
        softmax_ce(gpu, count)) {
        return -1;
    }

    /* Mean loss. */
    {
        float *sl = (float *)malloc((size_t)count * sizeof(float));
        float sum = 0.0f;
        cl_int err;
        if (sl == NULL) { return fail(gpu, "loss alloc", 0); }
        err = clEnqueueReadBuffer(gpu->queue, gpu->sample_loss, CL_TRUE, 0,
                                  (size_t)count * sizeof(float), sl, 0, NULL, NULL);
        if (err != CL_SUCCESS) { free(sl); return fail(gpu, "read loss", err); }
        for (int i = 0; i < count; ++i) { sum += sl[i]; }
        free(sl);
        if (loss_out != NULL) { *loss_out = sum / (float)count; }
    }

    /* Classifier backward. */
    if (zerok(gpu, gpu->dfeature, count * c->D) ||
        gemm_dx(gpu, gpu->dlogits, gpu->CW, gpu->dfeature, count, c->C, c->D) ||
        gemm_dw(gpu, gpu->feature, gpu->dlogits, gpu->GCW, count, c->C, c->D) ||
        colsum(gpu, gpu->dlogits, gpu->GCB, count, c->C) ||
        zerok(gpu, dout, count * c->S * c->D) ||
        scatter_cls(gpu, gpu->dfeature, dout, count)) {
        return -1;
    }

    for (l = c->L - 1; l >= 0; --l) {
        /* MLP backward. */
        if (zerok(gpu, gpu->dhlin, M * c->H) ||
            gemm_dx(gpu, dout, gpu->P[l].wo2, gpu->dhlin, M, c->D, c->H) ||
            gelu_bwd(gpu, gpu->dhlin, gpu->hidden[l], gpu->dh, M * c->H) ||
            gemm_dw(gpu, gpu->hidden_act[l], dout, gpu->G[l].wo2, M, c->D, c->H) ||
            colsum(gpu, dout, gpu->G[l].bo2, M, c->D) ||
            zerok(gpu, gpu->dln2, M * c->D) ||
            gemm_dx(gpu, gpu->dh, gpu->P[l].wi, gpu->dln2, M, c->H, c->D) ||
            gemm_dw(gpu, gpu->ln2[l], gpu->dh, gpu->G[l].wi, M, c->H, c->D) ||
            colsum(gpu, gpu->dh, gpu->G[l].bi, M, c->H)) {
            return -1;
        }

        /* LN2 backward + residual. */
        if (ln_bwd(gpu, gpu->res1[l], gpu->dln2, gpu->P[l].ln2g, gpu->dres1, gpu->norm, M) ||
            colsum(gpu, gpu->dln2, gpu->G[l].ln2b, M, c->D) ||
            colsum_mul(gpu, gpu->dln2, gpu->norm, gpu->G[l].ln2g, M, c->D) ||
            addi(gpu, gpu->dres1, dout, M * c->D)) {
            return -1;
        }

        /* MHA: recompute Q,K,V,context. */
        if (gemm(gpu, gpu->ln1[l], gpu->P[l].wq, gpu->P[l].bq, gpu->Q, M, c->D, c->D) ||
            gemm(gpu, gpu->ln1[l], gpu->P[l].wk, gpu->P[l].bk, gpu->K, M, c->D, c->D) ||
            gemm(gpu, gpu->ln1[l], gpu->P[l].wv, gpu->P[l].bv, gpu->V, M, c->D, c->D) ||
            attn_fwd(gpu, gpu->Q, gpu->K, gpu->V, gpu->prob_scratch, gpu->context, count)) {
            return -1;
        }

        /* Output projection backward. */
        if (zerok(gpu, gpu->dcontext, M * c->D) ||
            gemm_dx(gpu, gpu->dres1, gpu->P[l].wo, gpu->dcontext, M, c->D, c->D) ||
            gemm_dw(gpu, gpu->context, gpu->dres1, gpu->G[l].wo, M, c->D, c->D) ||
            colsum(gpu, gpu->dres1, gpu->G[l].bo, M, c->D)) {
            return -1;
        }

        /* Attention backward. */
        if (attn_bwd_scores(gpu, gpu->dcontext, gpu->V, gpu->prob[l], gpu->score_grad, count) ||
            attn_bwd_dv(gpu, gpu->prob[l], gpu->dcontext, gpu->dV, count) ||
            attn_bwd_dq(gpu, gpu->score_grad, gpu->K, gpu->dQ, count) ||
            attn_bwd_dk(gpu, gpu->score_grad, gpu->Q, gpu->dK, count)) {
            return -1;
        }

        /* QKV projection backward. */
        if (zerok(gpu, gpu->dln1, M * c->D) ||
            gemm_dx(gpu, gpu->dQ, gpu->P[l].wq, gpu->dln1, M, c->D, c->D) ||
            gemm_dx(gpu, gpu->dK, gpu->P[l].wk, gpu->dln1, M, c->D, c->D) ||
            gemm_dx(gpu, gpu->dV, gpu->P[l].wv, gpu->dln1, M, c->D, c->D) ||
            gemm_dw(gpu, gpu->ln1[l], gpu->dQ, gpu->G[l].wq, M, c->D, c->D) ||
            colsum(gpu, gpu->dQ, gpu->G[l].bq, M, c->D) ||
            gemm_dw(gpu, gpu->ln1[l], gpu->dK, gpu->G[l].wk, M, c->D, c->D) ||
            colsum(gpu, gpu->dK, gpu->G[l].bk, M, c->D) ||
            gemm_dw(gpu, gpu->ln1[l], gpu->dV, gpu->G[l].wv, M, c->D, c->D) ||
            colsum(gpu, gpu->dV, gpu->G[l].bv, M, c->D)) {
            return -1;
        }

        /* LN1 backward + residual. */
        if (ln_bwd(gpu, gpu->block_input[l], gpu->dln1, gpu->P[l].ln1g, din, gpu->norm, M) ||
            colsum(gpu, gpu->dln1, gpu->G[l].ln1b, M, c->D) ||
            colsum_mul(gpu, gpu->dln1, gpu->norm, gpu->G[l].ln1g, M, c->D) ||
            addi(gpu, din, gpu->dres1, M * c->D)) {
            return -1;
        }

        /* Swap dout / din. */
        tmp = dout;
        dout = din;
        din = tmp;
    }

    /* Embedding backward. */
    if (cls_pos_bwd(gpu, dout, count) ||
        patch_bwd(gpu, count) ||
        colsum(gpu, gpu->dpatches, gpu->GPB, count * c->P, c->D)) {
        return -1;
    }

    if (do_update && sgd_update(gpu, lr)) {
        return -1;
    }

    clFinish(gpu->queue);
    return 0;
}

/* ------------------------------------------------------------------------- */

int gpu_vit_forward(GpuVit *gpu, const float *images, size_t count, float *logits_out)
{
    cl_int err;

    if (gpu == NULL || images == NULL || logits_out == NULL || count == 0
        || count > (size_t)gpu->batch) {
        return -1;
    }

    err = clEnqueueWriteBuffer(gpu->queue, gpu->img, CL_TRUE, 0,
                               count * (size_t)gpu->cfg.img_h * gpu->cfg.img_w * gpu->cfg.ch * sizeof(float),
                               images, 0, NULL, NULL);
    if (err != CL_SUCCESS) { return fail(gpu, "write images", err); }

    if (run_forward(gpu, (int)count)) {
        return -1;
    }

    err = clEnqueueReadBuffer(gpu->queue, gpu->logits, CL_TRUE, 0,
                              count * (size_t)gpu->cfg.C * sizeof(float),
                              logits_out, 0, NULL, NULL);
    if (err != CL_SUCCESS) { return fail(gpu, "read logits", err); }
    clFinish(gpu->queue);
    return 0;
}

int gpu_vit_train_batch(GpuVit *gpu, const float *images, const size_t *labels,
                        size_t count, float learning_rate, float *loss)
{
    cl_int err;
    int *labels_i;

    if (gpu == NULL || images == NULL || labels == NULL || count == 0
        || count > (size_t)gpu->batch || learning_rate <= 0.0f) {
        return -1;
    }

    err = clEnqueueWriteBuffer(gpu->queue, gpu->img, CL_TRUE, 0,
                               count * (size_t)gpu->cfg.img_h * gpu->cfg.img_w * gpu->cfg.ch * sizeof(float),
                               images, 0, NULL, NULL);
    if (err != CL_SUCCESS) { return fail(gpu, "write images", err); }

    labels_i = (int *)malloc(count * sizeof(int));
    if (labels_i == NULL) { return fail(gpu, "labels alloc", 0); }
    for (size_t i = 0; i < count; ++i) {
        labels_i[i] = (int)labels[i];
    }
    err = clEnqueueWriteBuffer(gpu->queue, gpu->labels, CL_TRUE, 0,
                               count * sizeof(int), labels_i, 0, NULL, NULL);
    free(labels_i);
    if (err != CL_SUCCESS) { return fail(gpu, "write labels", err); }

    if (run_forward(gpu, (int)count)) {
        return -1;
    }
    if (run_backward(gpu, (int)count, learning_rate, loss, 1)) {
        return -1;
    }
    return 0;
}

int gpu_vit_compute_grads(GpuVit *gpu, const float *images, const size_t *labels,
                          size_t count, float *loss)
{
    cl_int err;
    int *labels_i;

    if (gpu == NULL || images == NULL || labels == NULL || count == 0
        || count > (size_t)gpu->batch) {
        return -1;
    }

    err = clEnqueueWriteBuffer(gpu->queue, gpu->img, CL_TRUE, 0,
                               count * (size_t)gpu->cfg.img_h * gpu->cfg.img_w * gpu->cfg.ch * sizeof(float),
                               images, 0, NULL, NULL);
    if (err != CL_SUCCESS) { return fail(gpu, "write images", err); }

    labels_i = (int *)malloc(count * sizeof(int));
    if (labels_i == NULL) { return fail(gpu, "labels alloc", 0); }
    for (size_t i = 0; i < count; ++i) {
        labels_i[i] = (int)labels[i];
    }
    err = clEnqueueWriteBuffer(gpu->queue, gpu->labels, CL_TRUE, 0,
                               count * sizeof(int), labels_i, 0, NULL, NULL);
    free(labels_i);
    if (err != CL_SUCCESS) { return fail(gpu, "write labels", err); }

    if (run_forward(gpu, (int)count)) {
        return -1;
    }
    return run_backward(gpu, (int)count, 0.0f, loss, 0);
}

int gpu_vit_read_params(GpuVit *gpu, float *host_out)
{
    cl_int err;
    if (gpu == NULL || host_out == NULL) {
        return -1;
    }
    err = clEnqueueReadBuffer(gpu->queue, gpu->params, CL_TRUE, 0,
                              gpu->layout.total * sizeof(float), host_out, 0, NULL, NULL);
    return err == CL_SUCCESS ? 0 : fail(gpu, "read params", err);
}

int gpu_vit_write_params(GpuVit *gpu, const float *host_in)
{
    cl_int err;
    if (gpu == NULL || host_in == NULL) {
        return -1;
    }
    err = clEnqueueWriteBuffer(gpu->queue, gpu->params, CL_TRUE, 0,
                               gpu->layout.total * sizeof(float), host_in, 0, NULL, NULL);
    return err == CL_SUCCESS ? 0 : fail(gpu, "write params", err);
}

int gpu_vit_read_grads(GpuVit *gpu, float *host_out)
{
    cl_int err;
    if (gpu == NULL || host_out == NULL) {
        return -1;
    }
    err = clEnqueueReadBuffer(gpu->queue, gpu->grads, CL_TRUE, 0,
                              gpu->layout.total * sizeof(float), host_out, 0, NULL, NULL);
    return err == CL_SUCCESS ? 0 : fail(gpu, "read grads", err);
}

int gpu_vit_sync_to_cpu(GpuVit *gpu, VisionTransformer *model)
{
    float *host;
    cl_int err;

    if (gpu == NULL || model == NULL) {
        return -1;
    }
    host = (float *)malloc(gpu->layout.total * sizeof(float));
    if (host == NULL) { return fail(gpu, "sync alloc", 0); }
    err = clEnqueueReadBuffer(gpu->queue, gpu->params, CL_TRUE, 0,
                              gpu->layout.total * sizeof(float), host, 0, NULL, NULL);
    if (err != CL_SUCCESS) { free(host); return fail(gpu, "read params", err); }
    unpack_params(host, &gpu->cfg, &gpu->layout, model);
    free(host);
    return 0;
}

size_t gpu_vit_parameter_count(const GpuVit *gpu)
{
    return gpu == NULL ? 0 : gpu->layout.total;
}

void gpu_vit_free(GpuVit *gpu)
{
    if (gpu == NULL) {
        return;
    }
    if (gpu->program != NULL) clReleaseProgram(gpu->program);
    if (gpu->queue != NULL) clReleaseCommandQueue(gpu->queue);
    if (gpu->ctx != NULL) clReleaseContext(gpu->ctx);
    free(gpu);
}
